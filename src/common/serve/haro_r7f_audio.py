# SPDX-License-Identifier: Apache-2.0
"""HTTP framing only. Native code validates and decodes the samples into the pinned ring."""
import base64
import re
import secrets
import struct

ROUTES = ("/v1/audio/transcriptions", "/omni/audio")
LIMIT = 1 << 22
ERROR = {"error": {"type": "server_error", "code": "audio_shard_not_loaded",
                   "message": "audio_shard_not_loaded"}}


def request(path, content_type, body, model):
    if not body or len(body) > LIMIT + 65536 or "\r" in content_type or "\n" in content_type:
        raise ValueError("invalid audio envelope")
    mime = content_type.split(";")[0].strip().lower()
    language = ""
    if mime == "multipart/form-data" and path == ROUTES[0]:
        from email import policy
        from email.parser import BytesParser
        msg = BytesParser(policy=policy.default).parsebytes(
            b"Content-Type: " + content_type.encode("ascii") + b"\r\n\r\n" + body)
        if msg.defects or not msg.is_multipart() or len(msg.get_payload()) > 4:
            raise ValueError("malformed form")
        fields = {}
        for p in msg.iter_parts():
            name = p.get_param("name", header="content-disposition")
            if (p.defects or p.is_multipart() or p.get_content_disposition() != "form-data"
                    or p.get("Content-Transfer-Encoding") or name in fields
                    or name not in ("file", "model", "language", "response_format")):
                raise ValueError("invalid form field")
            fields[name] = p.get_payload(decode=True)
            if name == "file":
                mime = p.get_content_type() if "Content-Type" in p else "application/octet-stream"
        body = fields.get("file", b"")
        model = fields.get("model", b"").decode("utf8")
        language = fields.get("language", b"").decode("ascii")
        if (not model or len(model) > 256 or fields.get("response_format", b"json") != b"json"
                or (language and not re.fullmatch("[a-zA-Z-]{2,16}", language))):
            raise ValueError("expected model, optional language tag and JSON response")
    if not body or len(body) > LIMIT:
        raise ValueError("empty or oversized audio")
    if mime in ("audio/wav", "audio/x-wav", "audio/wave"):
        fmt = "wav"
    elif mime in ("audio/mha1", "application/x-mha1") and path == ROUTES[1]:
        fmt = "mha1"
    elif mime in ("audio/pcm", "audio/pcm16", "application/octet-stream"):
        fmt = "pcm16"
        if mime == "application/octet-stream":
            if body.startswith(b"RIFF"):
                fmt = "wav"
            elif path == ROUTES[1] and body.startswith(b"MHA1"):
                fmt = "mha1"
        if mime.startswith("audio/") and any(
                s.strip().lower() not in ("rate=16000", "channels=1", "format=s16le")
                for s in content_type.split(";")[1:] if content_type.lower().startswith("audio/")):
            raise ValueError("expected 16 kHz mono PCM16 LE")
    else:
        raise ValueError("unsupported audio content type")
    prompt = "Transcribe this audio exactly" + (" in " + language if language else "") + "."
    audio = {"format": fmt, "data": base64.b64encode(body).decode("ascii")}
    return {"model": model, "max_tokens": 131072, "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": audio}, {"type": "text", "text": prompt}]}]}


def shape(fmt, data):
    if (not isinstance(data, str) or len(data) > 4*((LIMIT+2)//3) or len(data) % 4
            or not re.fullmatch(r"[a-zA-Z0-9+/]+={0,2}", data)):
        raise ValueError("invalid audio base64")
    size = 3*(len(data)//4) - (2 if data.endswith("==") else int(data.endswith("=")))
    if size > LIMIT or base64.b64encode(base64.b64decode(data[-4:], validate=True)).decode() != data[-4:]:
        raise ValueError("invalid audio length or padding")

    def header(offset, count):
        if offset + count > size:
            raise ValueError("short audio header")
        start = offset % 3
        return base64.b64decode(data[offset//3*4:((offset+count+2)//3)*4],
                                validate=True)[start:start+count]

    rate, length = 16000, size
    if fmt == "mha1":
        h = header(0, 48)
        nf = int.from_bytes(h[12:14], "little")
        if (h[:5] != b"MHA1\x01" or h[8:12] != bytes(4) or not 1 <= nf <= 32
                or size % 16 or size > 5232 or int.from_bytes(h[28:32], "little") != size):
            raise ValueError("expected one sequence-zero MHA1 record")
        bits, n = h[6], int.from_bytes(h[14:16], "little")
        scales = (2*n+15) & ~15
        mask = int.from_bytes(h[32:36], "little")
        if (bits not in (2,3,4,10) or h[5] != (2 if bits==10 else 1) or h[7] != 1
                or mask >> nf or bin(mask).count("1") != n or any(h[36:48])
                or struct.unpack_from("<HHII",h,16) != (16,48932,scales,n*bits*16)
                or size != 48 + scales + n*bits*16):
            raise ValueError("invalid MHA1 packet structure")
        return (nf+3)//4
    if fmt == "wav":
        if header(0, 12) != struct.pack("<4sI4s", b"RIFF", size-8, b"WAVE"):
            raise ValueError("expected WAV RIFF")
        offset, rate, length = 12, 0, 0
        for _ in range(64):
            if offset == size:
                break
            tag, n = struct.unpack("<4sI", header(offset, 8))
            offset += 8
            if tag == b"fmt ":
                if rate or n < 16:
                    raise ValueError("invalid WAV format")
                a, c, rate, speed, step, bits = struct.unpack("<HHIIHH", header(offset, 16))
                if (a, c, speed, step, bits) != (1, 1, 2*rate, 2, 16) or not 8000 <= rate <= 48000:
                    raise ValueError("expected mono PCM16 WAV")
            elif tag == b"data":
                if not rate or length or not n:
                    raise ValueError("invalid WAV payload")
                length = n
            offset += n + (n & 1)
        if not length or offset != size:
            raise ValueError("inconsistent WAV extent")
    elif fmt != "pcm16":
        raise ValueError("expected wav or pcm16")
    samples = ((length//2)*16000 + rate - 1)//rate
    if length % 2 or not 400 <= samples <= 480000:
        raise ValueError("expected 25 ms to 30 s of PCM16")
    return (1+(samples-400)//160+3)//4


def extract(req, route=None):
    found = None
    if not isinstance(req.get("messages"), list):
        return None
    for message in req["messages"]:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "input_audio":
                continue
            block = part.get("input_audio")
            if found or message.get("role") != "user" or not isinstance(block, dict):
                raise ValueError("expected one user input_audio block")
            fmt, data = block.get("format"), block.get("data")
            if fmt == "mha1" and route != ROUTES[1]:
                raise ValueError("MHA1 requires /omni/audio")
            count = shape(fmt, data)
            marker = str(10**40 + secrets.randbelow(9*10**40))
            part.clear()
            part.update(type="text", text="\n"+marker+"\n")
            found = marker, count, fmt, data
    if found and (req.get("haro_prefix") is not None or req.get("haro_mcp") or "memory_mounts" in req):
        raise ValueError("audio requires an independent request")
    return found


def splice(tok, ids, cancel):
    marker, count, fmt, data = cancel._r7audio
    seq = list(tok.encode(marker, parse_special=False))
    matches = [i for i, token in enumerate(ids) if seq and token == seq[0] and ids[i:i+len(seq)] == seq]
    if len(matches) != 1 or matches[0]+len(seq) >= len(ids):
        raise ValueError("audio placeholder did not survive the chat template")
    i = matches[0]
    cancel._r7wire = f"{i}:{count}:{fmt}:{data}"
    cancel._r7audio = None
    return ids[:i] + [0]*count + ids[i+len(seq):]


def decorate(head, cancel):
    wire = getattr(cancel, "_r7wire", None)
    if not wire:
        return head
    if not head.startswith(("GENI ", "BGENI ")):
        raise ValueError("audio requires native multimodal prefill")
    return head.replace("GENI ", "GENM ", 1) + " " + wire


def response(result, route):
    if not route or "error" in result:
        return result
    return {"text": result["choices"][0]["message"]["content"]}
