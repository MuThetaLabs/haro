// Single-owner HTTP/1.1 audio transport. No engine commands or client filenames.
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif
#include "../audio/hap1_internal.hpp"
#include <nlohmann/json.hpp>
#include "unicode-data.h"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <thread>
#include <queue>
#include <unordered_map>
#include <tuple>
#include <cctype>
#include <cstdio>

namespace haro::audio::hap1 {
namespace {
using J=nlohmann::json;
using Str=std::string;
using Clock=std::chrono::steady_clock;
using namespace std::chrono_literals;
#ifdef _WIN32
using Sock=SOCKET;
constexpr Sock invalid=INVALID_SOCKET;
constexpr int noPipe=0;
bool again() { int e=WSAGetLastError(); return e==WSAEWOULDBLOCK || e==WSAEINTR; }
void closeSock(Sock s) { if (s!=invalid) closesocket(s); }
bool nonblock(Sock s) { u_long x=1;return ioctlsocket(s,FIONBIO,&x)==0; }
struct Net {
    WSADATA data{};
    Net(){check(WSAStartup(MAKEWORD(2,2),&data)==0,"winsock");}
    ~Net(){WSACleanup();}
};
#else
using Sock=int;
constexpr Sock invalid=-1;
constexpr int noPipe=MSG_NOSIGNAL;
bool again(){return errno==EINTR || errno==EWOULDBLOCK || errno==EAGAIN;}
void closeSock(Sock s){if (s!=invalid) ::close(s);}
bool nonblock(Sock s){int x=fcntl(s,F_GETFL,0);return x>=0 && fcntl(s,F_SETFL,x|O_NONBLOCK)==0;}
struct Net {};
#endif
struct Socket {
    Sock fd=invalid;
    Socket()=default;
    Socket(const Socket&)=delete;
    Socket& operator=(const Socket&)=delete;
    ~Socket(){closeSock(fd);}
    bool dead() const {
        char c=0;
        auto n=::recv(fd,&c,1,MSG_PEEK);
        return n==0 || (n<0 && !again());
    }
    int pull(void* dst,size_t n) {
        check(n!=0,"body size",413);
        auto k=::recv(fd,static_cast<char*>(dst),int(std::min(n,size_t(INT_MAX))),0);
        if (k<0 && again()) return 0;
        check(k>0,"truncated request");
        return int(k);
    }
    bool sendAll(const Str& data,int timeout) {
        auto t=Clock::now();
        for (size_t i=0;i<data.size();) {
            auto z=::send(fd,data.data()+i,int(std::min(data.size()-i,size_t(INT_MAX))),noPipe);
            if (z>0) {i+=size_t(z);t=Clock::now();}
            else if (z<0 && again() && Clock::now()-t<std::chrono::milliseconds(timeout)) std::this_thread::sleep_for(1ms);
            else return false;
        }
        return true;
    }
    bool json(int status,const J& obj,int timeout) {
        Str b=obj.dump(-1,' ',false,J::error_handler_t::replace);
        return sendAll("HTTP/1.1 "+std::to_string(status)+(status==200?" OK":" Error")+
             "\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: "+
             std::to_string(b.size())+"\r\n\r\n"+b,timeout);
    }
};
Str lower(Str s) { for (char& c:s) if (c>='A'&&c<='Z') c=char(c+32);return s; }
size_t number(const Str& s,unsigned radix=10) {
    size_t n=0;
    check(!s.empty(),"empty number");
    for (unsigned char c:lower(s)) {
        unsigned d=c>='0'&&c<='9'?unsigned(c-'0'):c>='a'&&c<='f'?unsigned(c-'a'+10):16u;
        check(d<radix && n<=(SIZE_MAX-d)/radix,"invalid number"); n=n*radix+d;
    }
    return n;
}
uint32_t cp(const Str& text,size_t& i) {
    unsigned char c=text[i++];
    if (c<128) return c;
    uint32_t v=c<224?c&31:c<240?c&15:c&7;
    for (int n=c<224?1:c<240?2:3;n>0;--n) {
        check(i<text.size() && (text[i]&192)==128,"UTF8");
        v=v*64+(text[i++]&63);
    }
    return v;
}
struct Tokenizer {
    std::vector<Str> pieces;
    std::unordered_map<Str,int> vocab;
    struct Merge { int rank,id; };
    std::unordered_map<uint64_t,Merge> ranks;
    static uint64_t key(int a,int b){return (uint64_t(a)<<32)|unsigned(b);}
    void load(const Str& base) {
        auto cfg=J::parse(std::ifstream(base+"/tokenizer.json"));
        check(cfg.at("model")=="gpt2" && cfg.at("pre")=="qwen4" && cfg.at("ignore_merges")==true &&
              cfg.at("vocab_size")==248320 && cfg.at("special_ids").at("tokenizer.ggml.eos_token_id")==248046,
              "Qwen4 tokenizer");
        auto v=J::parse(std::ifstream(base+"/vocab.json"));
        auto types=J::parse(std::ifstream(base+"/token_type.json"));
        check(v.size()==248320 && types.size()==v.size(),"vocab size");
        pieces.resize(v.size());
        int map[512],next=256;
        std::fill_n(map,512,-1);
        for(int b=0;b<=255;b++) {
            int u=(b>=33&&b<=126)||(b>=161&&b<=172)||b>=174?b:next++;
            map[u]=b;
        }
        for (auto it=v.begin();it!=v.end();++it) {
            check(it.value().is_number_unsigned() && it.value()<v.size(),"vocab index");
            int id=it.value().get<int>();
            check(id>=0 && id<int(v.size()),"vocab index");
            if (types.at(id)!=1) continue;
            auto& s=pieces[id];
            check(s.empty(),"duplicate token");
            for (size_t i=0;i<it.key().size();) {
                uint32_t u=cp(it.key(),i);
                check(u<512 && map[u]>=0,"byte alphabet");
                s+=char(map[u]);
            }
            check(!s.empty() && vocab.emplace(s,id).second,"duplicate piece");
        }
        for (auto [word,id]:std::initializer_list<std::pair<const char*,int>>{
             {"<|im_start|>",248045},{"<|im_end|>",248046},{"<|audio_start|>",248070},
             {"<|audio_end|>",248071},{"<|audio_pad|>",248076},{"<|image_pad|>",248056},
             {"<|vision_start|>",248053},{"<|vision_end|>",248054},{"<think>",248068},{"</think>",248069}})
            check(v.at(word)==id && pieces[id].empty(),"control IDs");
        for(int i=0;i<256;i++) check(vocab.count(Str(1,char(i)))!=0,"missing byte");
        std::ifstream file(base+"/merges.txt");
        Str s; int rank=0;
        while (std::getline(file,s)) {
            if (!s.empty() && s.back()=='\r') s.pop_back();
            size_t mid=s.find(' ');
            check(mid!=Str::npos,"merges");
            Str a=s.substr(0,mid),b=s.substr(mid+1);
            int x=v.at(a).get<int>(),y=v.at(b).get<int>(),z=v.at(a+b).get<int>();
            check(!pieces[x].empty() && !pieces[y].empty() && pieces[z]==pieces[x]+pieces[y] &&
                  ranks.emplace(key(x,y),Merge{rank++,z}).second,"merge table");
        }
        check(cfg.at("n_merges")==rank,"merge count");
        std::vector<int64_t> gold;
        encode("system\nReasoning effort is set to off.",gold);
        check(gold==std::vector<int64_t>({8678,198,24342,286,4879,369,716,310,974,13}),"template golden");
        encode("\nuser\nassistant\n",gold);
        Str round;
        for (auto id:gold) round+=pieces[size_t(id)];
        check(round=="system\nReasoning effort is set to off.\nuser\nassistant\n","detokenizer golden");
    }
    void piece(const Str& s,std::vector<int64_t>& out) const {
        auto found=vocab.find(s);
        if (found!=vocab.end()) {out.push_back(found->second);return;}
        struct Node {int prev,next,id;};
        std::vector<Node> v;
        for (int i=0;i<int(s.size());i++) v.push_back({i-1,i+1,vocab.at(s.substr(size_t(i),1))});
        using Item=std::tuple<int,int,int,int>;
        std::priority_queue<Item,std::vector<Item>,std::greater<Item>> heap;
        auto offer=[&](int i){
            if (i<0 || v[i].next>=int(v.size())) return;
            int j=v[i].next;
            auto it=ranks.find(key(v[i].id,v[j].id));
            if (it!=ranks.end()) heap.emplace(it->second.rank,i,j,it->second.id);
        };
        for (int i=0;i<int(v.size());i++) offer(i);
        while (!heap.empty()) {
            auto [rank,i,j,z]=heap.top();heap.pop();
            if (v[i].id<0 || v[i].next!=j) continue;
            auto e=ranks.find(key(v[i].id,v[j].id));
            if (e==ranks.end() || e->second.rank!=rank) continue;
            v[i].id=z; v[i].next=v[j].next; v[j].id=-1;
            if (v[i].next<int(v.size())) v[v[i].next].prev=i;
            offer(v[i].prev);offer(i);
        }
        for (auto n:v) if (n.id>=0) out.push_back(n.id);
    }
    void encode(const Str& text,std::vector<int64_t>& out) const {
        struct Char {size_t at;uint32_t u;unsigned flags;};
        std::vector<Char> v;
        check(text.size()<INT_MAX,"text extent",413);
        for (size_t i=0;i<text.size();) {
            size_t at=i;
            uint32_t u=cp(text,i);
            auto it=std::upper_bound(unicode_ranges_flags.begin(),unicode_ranges_flags.end(),u,
                 [](uint32_t x,const auto& y){return x<y.first;});
            unsigned f=(it-1)->second;
            v.push_back({at,u,f});
        }
        size_t n=v.size();
        auto lm=[&](size_t i){return i<n && (v[i].flags&20);};
        auto num=[&](size_t i){return i<n && (v[i].flags&2);};
        auto nl=[&](size_t i){return i<n && (v[i].u==10 || v[i].u==13);};
        auto ws=[&](size_t i){return i<n && unicode_set_whitespace.count(v[i].u)!=0;};
        auto punct=[&](size_t i){return i<n && !ws(i) && !num(i) && !lm(i);};
        for (size_t i=0;i<n;) {
            size_t j=i;
            if (v[i].u==39) for (const char* q:{"'s","'t","'re","'ve","'m","'ll","'d"}) {
                if (lower(text.substr(v[i].at,std::strlen(q)))==q) {j+=std::strlen(q); break;}
            }
            if (j==i) {
                if (lm(i) || (!nl(i) && !num(i) && lm(i+1))) {
                    if (!lm(j)) j++;
                    while (lm(j)) ++j;
                } else if (num(i)) j++;
                else if (punct(i) || (v[i].u==32 && punct(i+1))) {
                    if (v[j].u==32) j++;
                    while (punct(j)) j++;
                    while (nl(j)) j++;
                } else {
                    size_t last=0;
                    while (ws(j)) { if (nl(j)) last=j+1; ++j; }
                    if (last) j=last;
                    else if (j<n && j>i+1) --j;
                }
            }
            check(j>i && j<=n,"pretokenizer");
            piece(text.substr(v[i].at,(j<n?v[j].at:text.size())-v[i].at),out);
            i=j;
        }
    }
};

struct JsonBody {
    Str text, quoted;
    bool string=false,escape=false,data=false,closed=false,key=false,colon=false;
    int pos=0;
    unsigned code=0,pad=0;
    void base64(unsigned char c,Lease& l) {
        check(!closed,"base64 trailer");
        unsigned d=0;
        if (c=='=') {check(pos>=2,"base64 padding");++pad;}
        else {
            check(!pad,"base64 padding");
            d=c>='A'&&c<='Z'?c-'A':c>='a'&&c<='z'?c-'a'+26:
              c>='0'&&c<='9'?c-'0'+52:c=='+'?62:c=='/'?63:64;
            check(d<64,"base64 digit");
        }
        code=(code<<6)|d;
        if (++pos==4) {
            check(!(pad==1 && (code&255)) && !(pad==2 && (code&65535)),"base64 pad bits");
            check(3-pad<=l.owner->capacity-l.bytes,"audio extent",413);
            for (unsigned j=0;j<3-pad;j++) l.host[l.bytes++]=static_cast<unsigned char>(code>>(16-8*j));
            closed=pad!=0; pos=0;code=0;
        }
    }
    bool seen=false;
    void byte(char c,Lease& l) {
        if (data && c!='"') {base64(static_cast<unsigned char>(c),l);return;}
        check(text.size()<size_t(l.owner->cfg.meta),"JSON metadata",413);
        text+=c;
        if (data) {
            check(!pos && l.bytes,"base64 tail"); data=false;return;
        }
        if (string) {
            if (escape) {escape=false;quoted+=c;}
            else if (c=='\\') {escape=true;quoted+=c;}
            else if (c=='"') {string=false;key=quoted=="data";}
            else quoted+=c;
        } else if (c!=' ' && c!='\r' && c!='\n' && c!='\t') {
            if (c=='"') {
                if (colon) {check(!seen,"duplicate data");seen=data=true;}
                else {string=true;quoted.clear();}
            }
            colon=key && c==':'; key=false;
        }
    }
    J parse() {
        check(seen && !string && !data,"missing audio");
        std::vector<std::set<Str>> names;
        size_t fields=0;
        auto j=J::parse(text,[&](int,J::parse_event_t e,J& v){
            if (e==J::parse_event_t::object_start) names.emplace_back();
            else if (e==J::parse_event_t::key) {
                Str k=v.get<Str>();
                check(!names.empty() && names.back().insert(k).second,"duplicate field");
                fields+=k=="data";
            } else if (e==J::parse_event_t::object_end) names.pop_back();
            return true;
        });
        check(fields==1,"ambiguous audio data");
        return j;
    }
};
unsigned le16(const unsigned char* p){return p[0]|(unsigned(p[1])<<8);}
unsigned le32(const unsigned char* p){return le16(p)|(le16(p+2)<<16);}
void waveform(Lease& l,bool wav) {
    size_t off=0,sz=l.bytes;
    int rate=16000,ch=1;
    if (wav) {
        const auto* b=l.host;
        check(l.bytes>=12 && !std::memcmp(b,"RIFF",4) && le32(b+4)==l.bytes-8 &&
              !std::memcmp(b+8,"WAVE",4),"WAV length");
        std::set<unsigned> tags;
        bool fmt=false;
        for (size_t i=12;i<l.bytes;) {
            check(l.bytes-i>=8 && tags.insert(le32(b+i)).second,"WAV chunk");
            size_t n=le32(b+i+4), pos=i+8;
            check(n+(n&1)<=l.bytes-pos,"truncated RIFF padding");
            if (!std::memcmp(b+i,"fmt ",4)) {
                check(n==16 || (n==18 && le16(b+pos+16)==0),"WAV fmt");
                const auto* p=b+pos;
                ch=int(le16(p+2));
                unsigned r=le32(p+4);
                check(le16(p)==1 && (ch==1||ch==2) && r>=8000 && r<=48000 && le16(p+14)==16,"PCM16 WAV only",415);
                rate=int(r);
                check(le16(p+12)==2u*ch && le32(p+8)==2u*ch*r,"WAV stride");
                fmt=true;
            } else if (!std::memcmp(b+i,"data",4)) {
                check(fmt,"missing WAV fmt"); off=pos; sz=n;
            }
            i=pos+n+(n&1);
        }
        check(off && l.bytes-sz<=size_t(l.owner->cfg.meta),"missing WAV payload or overhead");
    }
    check(sz && !(sz%size_t(2*ch)) && sz/(2*ch)<=INT_MAX,"unaligned PCM");
    l.publish(int(sz/(2*ch)),rate,ch,off,true);
}
struct Image {
    size_t pos=0;
    int nx=0,ny=0;
    std::vector<float> data;
    void load(const Str& root,const Str& id,int d,int ctx) {
        check(id.size()==32 && id.find_first_not_of("0123456789abcdef")==Str::npos,"invalid image handle");
        std::ifstream f(root+"/vision/"+id+".sve1",std::ios::binary);
        int32_t h[5]{};
        check(f.read(reinterpret_cast<char*>(h),20) && h[0]==0x31455653 && h[1]>0 && h[1]<=ctx &&
              h[2]>0 && h[3]>0 && int64_t(h[2])*h[3]==h[1] && h[4]==d,"SVE1 layout");
        nx=h[2];ny=h[3];
        const size_t words=mul(h[1],d);
        f.seekg(0,std::ios::end);
        check(f.tellg()==std::streampos(plus(20,mul(words,4))),"SVE1 size");
        f.seekg(20);
        data.resize(words);
        check(f.read(reinterpret_cast<char*>(data.data()),std::streamsize(mul(data.size(),4))) &&
              f.peek()==EOF && std::all_of(data.begin(),data.end(),[](float a){return std::isfinite(a);}),"SVE1 rows");
    }
};
enum class Path791 { Chat,Raw,Transcribe };
struct Peer {
    Socket sock;
    Lease* lease=nullptr;
    Request req;
    Binding binding;
    Clock::time_point last=Clock::now();
    Str header,chunk,line,boundary,end,text,pending,model="haro";
    JsonBody json;
    Path791 path=Path791::Chat;
    bool completed=false,chunked=false,headers=false,part=false,ready=false,stream=false,sent=false,failed=false;
    size_t left=0,expected=0;
    int trailer=0,generated=0;
    std::vector<Image> images;
    std::vector<const float*> rows;
    void parseHeader(const Config& cfg) {
        size_t p=header.find("\r\n");
        Str start=header.substr(0,p);
        if (start=="POST /omni/audio HTTP/1.1") path=Path791::Raw;
        else if (start=="POST /v1/audio/transcriptions HTTP/1.1") path=Path791::Transcribe;
        else check(start=="POST /v1/chat/completions HTTP/1.1","audio POST required");
        std::map<Str,Str> fields;
        for (p+=2;p<header.size()-2;) {
            size_t e=header.find("\r\n",p),q=header.find(':',p);
            check(e!=Str::npos && q>p && q<e,"HTTP header");
            Str k=lower(header.substr(p,q-p));
            check(k.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-_")==Str::npos,"header name");
            ++q;
            while (q<e && (header[q]==' '||header[q]=='\t')) ++q;
            check(fields.emplace(k,header.substr(q,e-q)).second,"duplicate header");
            p=e+2;
        }
        check(!fields.count("content-encoding"),"content encoding",415);
        chunked=fields.count("transfer-encoding")!=0;
        check(chunked!=(fields.count("content-length")!=0),"HTTP framing");
        if (chunked) check(lower(fields.at("transfer-encoding"))=="chunked" && path==Path791::Raw,"unsupported chunks",415);
        else {
            left=number(fields.at("content-length"));
            check(left!=0,"empty audio request");
            check(left<=plus(mul(plus(lease->owner->capacity,2)/3,4),cfg.meta),"request too large",413);
        }
        const auto& content=fields["content-type"];
        auto ct=lower(content);
        if (path==Path791::Raw) {
            check(ct=="audio/pcm" || ct=="audio/pcm;rate=16000;channels=1","PCM mono 16 kHz",415);
            expected=mul(number(fields["x-samples"]),2);
            check(expected<=2*size_t(cfg.samples),"PCM duration",413);
            check(expected>=800 && (chunked || left==expected),"PCM sample count");
        } else if (path==Path791::Chat) {
            check(ct=="application/json"||ct=="application/json; charset=utf-8","JSON required",415);
        } else {
            Str pre="multipart/form-data; boundary=";
            check(ct.compare(0,pre.size(),pre)==0,"multipart WAV required",415);
            boundary=content.substr(pre.size());
            if (boundary.size()>1 && boundary.front()=='"' && boundary.back()=='"') boundary=boundary.substr(1,boundary.size()-2);
            check(!boundary.empty() && boundary.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")==Str::npos,"bad boundary");
            end="\r\n--"+boundary+"--\r\n";
        }
        if (fields.count("x-max-tokens")) {
            auto n=number(fields.at("x-max-tokens"));
            check(n && n<=INT_MAX,"max tokens");req.limit=int(n);
        }
        if (fields.count("expect")) check(lower(fields.at("expect"))=="100-continue" &&
                sock.sendAll("HTTP/1.1 100 Continue\r\n\r\n",cfg.timeout),"HTTP expect");
        headers=true;
    }
    bool readLine(Str& s,size_t cap,bool block) {
        char c=0;
        if (!sock.pull(&c,1)) return false;
        check(c=='\r'||c=='\n'||c=='\t'||(c>=32 && c<=126),"invalid HTTP framing");
        check(s.size()<cap,"metadata too large",413);
        s+=c;
        if (block) return s.size()>=4 && s.compare(s.size()-4,4,"\r\n\r\n")==0;
        return s.size()>=2 && s.compare(s.size()-2,2,"\r\n")==0;
    }
    // Return after a bounded amount of socket work. Each peer owns a distinct slab.
    void step(const Config& cfg) {
        auto& a=*lease;
        if (!headers) {
            auto n=header.size();
            if (readLine(header,cfg.meta,true)) parseHeader(cfg);
            if (header.size()>n) last=Clock::now();
            return;
        }
        if (path==Path791::Raw) {
            if (chunked && !left) {
                auto n=chunk.size();
                bool got=readLine(chunk,cfg.meta,false);
                if (chunk.size()>n) last=Clock::now();
                if (!got) return;
                chunk.resize(chunk.size()-2);
                if (trailer) {
                    check(chunk.empty(),"chunk delimiter");
                    if (trailer==2) {check(a.bytes==expected,"short PCM"); waveform(a,false); ready=true;}
                    trailer=0;
                } else {
                    left=number(chunk,16);
                    check(left<=expected-a.bytes,"chunk exceeds PCM extent");
                    if (!left) trailer=2;
                }
                chunk.clear();return;
            }
            int k=sock.pull(a.host+a.bytes,left);
            if (!k) return;
            a.bytes+=size_t(k);left-=size_t(k);
            if (chunked && !left) trailer=1;
            if (!chunked && !left) {check(a.bytes==expected,"PCM extent"); waveform(a,false); ready=true;}
            else if (a.bytes>=800) a.publish(int(a.bytes/2),16000,1,0,false);
        } else if (path==Path791::Transcribe) {
            if (!part) {
                auto n=line.size();
                bool done=readLine(line,cfg.meta,true);
                if (line.size()>n) last=Clock::now();
                if (!done) return;
                check(line.compare(0,boundary.size()+4,"--"+boundary+"\r\n")==0 &&
                      lower(line).find("content-disposition: form-data; name=\"file\"")!=Str::npos &&
                      line.size()+end.size()<left,"multipart file framing");
                left-=line.size()+end.size();
                check(left<=a.owner->capacity,"WAV size",413);
                part=true;line.clear();return;
            }
            if (left) {
                int k=sock.pull(a.host+a.bytes,left); if (!k) return;
                a.bytes+=size_t(k);left-=size_t(k);
            } else {
                char c=0;if (!sock.pull(&c,1)) return;
                check(c==end[line.size()],"multipart trailer");
                line+=c;
                if (line==end) {waveform(a,true);ready=true;}
            }
        } else {
            char buf[8192]; // wire fragment only, decoded PCM goes straight to the mapped lease
            int k=sock.pull(buf,std::min(sizeof(buf),left)); if (!k) return;
            for (int i=0;i<k;i++) json.byte(buf[i],a);
            left-=size_t(k); ready=!left;
        }
        last=Clock::now();
    }


    void render(const Tokenizer& tok,const Str& root,int ctx) {
        auto& l=*lease;
        const int d=l.owner->w.D;
        auto& ids=req.ids;
        ids.push_back(248045);
        tok.encode("system\nReasoning effort is set to off.",ids);
        ids.insert(ids.end(),{248046,198,248045,846,198});
        auto audio=[&](){
            check(req.pos<0 && l.state==State::Sealed,"audio span");
            ids.push_back(248070);
            check(ids.size()+l.signal.A<size_t(ctx),"audio context",413);
            req.pos=int(ids.size());req.count=l.signal.A;
            ids.insert(ids.end(),req.count,0);
            ids.push_back(248071);
        };
        if (path==Path791::Chat) {
            auto rootj=json.parse();
            check(rootj.is_object(),"chat object");
            for (auto it=rootj.begin();it!=rootj.end();++it) {
                const auto& k=it.key();
                check(k=="messages" || k=="model" || k=="stream" || k=="max_tokens" ||
                      k=="max_completion_tokens" || (k=="temperature" && it.value()==0) ||
                      (k=="reasoning_effort" && it.value()=="off"),"unsupported audio option");
            }
            stream=rootj.value("stream",false);
            model=rootj.value("model",Str("haro"));
            for (auto key:{"max_tokens","max_completion_tokens"}) if (rootj.contains(key)) {
                const auto& v=rootj.at(key);
                check(!req.limit && v.is_number_integer() && v>0 && v<=INT_MAX,"output budget");
                req.limit=v.get<int>();
            }
            const auto& messages=rootj.at("messages");
            check(messages.is_array() && messages.size()==1 && messages.at(0).size()==2 &&
                messages.at(0).at("role")=="user","one user message required");
            const auto& parts=messages.at(0).at("content");
            check(parts.is_array(),"typed parts required");
            for (const auto& part:parts) {
                check(part.is_object() && part.size()==2,"unexpected part fields");
                Str kind=part.at("type").get<Str>();
                if (kind=="text") tok.encode(part.at("text").get<Str>(),ids);
                else if (kind=="input_audio") {
                    const auto& item=part.at("input_audio");
                    check(item.is_object() && item.size()==2 && item.at("data")=="" && req.pos<0,"one audio part required");
                    Str fmt=item.at("format").get<Str>();
                    check(fmt=="pcm16" || fmt=="wav","audio format",415);
                    waveform(l,fmt=="wav"); audio();
                } else if (kind=="input_image") {
                    Image im;
                    check(ids.size()<size_t(ctx),"image extent",413);
                    im.load(root,part.at("image_id").get<Str>(),d,ctx-int(ids.size()));
                    ids.push_back(248053);
                    im.pos=ids.size();
                    size_t n=im.data.size()/d;
                    check(im.pos+n<size_t(ctx),"image context",413);
                    ids.insert(ids.end(),n,248056);ids.push_back(248054);
                    images.emplace_back(std::move(im));
                } else throw Failure{415,"unsupported content"};
                check(ids.size()<size_t(ctx),"context exceeded",413);
            }
        } else {
            audio();tok.encode("Transcribe the clip.",ids);
        }
        check(req.pos>=0 && req.count>0,"one audio input required");
        ids.insert(ids.end(),{248046,198,248045,74455,198,248068,248069});
        check(ids.size()<size_t(ctx-8),"prompt exceeds context",413);
        const int room=ctx-8-int(ids.size());
        if (!req.limit) req.limit=ctx>=262144?131072:ctx>=131072?65536:room;
        check(req.limit<=room,"prompt plus output plus 8 exceeds context",413);
        rows.assign(ids.size(),nullptr);
        size_t k=0;
        int base=0;
        for (size_t i=0;i<l.owner->cells;) {
            if (k<images.size() && images[k].pos==i) {
                auto& im=images[k++];
                for (int j=0;j<im.nx*im.ny;++j,++i) {
                    check(i<ids.size() && ids[i]==248056,"overlapping image span");
                    rows[i]=im.data.data()+size_t(j)*d;
                    l.positions[3*i]=base;l.positions[3*i+1]=base+j/im.nx;l.positions[3*i+2]=base+j%im.nx;
                }
                base+=std::max(im.nx,im.ny);
            } else {
                l.positions[3*i]=l.positions[3*i+1]=l.positions[3*i+2]=base;
                ++base;++i;
            }
        }
        for(int j=0;j<req.count;++j) check(ids[req.pos+j]==0 && !rows[req.pos+j],"overlapping audio");
    }
    bool event(const J& j,int timeout) {
        if (!sent) {
            if (!sock.sendAll("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nCache-Control: no-cache\r\n\r\n",timeout)) return false;
            sent=true;
        }
        return sock.sendAll("data: "+j.dump(-1,' ',false,J::error_handler_t::replace)+"\n\n",timeout);
    }
    J reply(const J& payload,const J& reason,bool usage) const {
        J choice={{"index",0},{"finish_reason",reason}};
        choice[stream?"delta":"message"]=payload;
        J result={{"id","chatcmpl-"+std::to_string(req.ticket)},{"object",stream?"chat.completion.chunk":"chat.completion"},
                  {"model",model},{"choices",J::array({choice})}};
        if (usage) result["usage"]={{"prompt_tokens",req.ids.size()},{"completion_tokens",generated},
                                    {"total_tokens",req.ids.size()+size_t(generated)}};
        return result;
    }
    void error(int code,const char* why,int timeout) noexcept {
        if (failed) return;
        failed=true;
        try {
            J e={{"error",{{"message",why},{"code",code}}}};
            if (!sent) sock.json(code,e,timeout);
            else if (stream) event(e,timeout);
        } catch(...) {}
    }
    bool emit(const Str& piece,int timeout) {
        ++generated;
        if (!stream) {text+=piece;return true;}
        if (!sent && !event(reply(J{{"role","assistant"}},nullptr,false),timeout)) return false;
        pending+=piece;
        size_t n=0;
        while (n<pending.size()) {
            unsigned char c=pending[n];
            size_t m=c<192?1:c<224?2:c<240?3:4;
            if (m>pending.size()-n) break;
            n+=m;
        }
        if (!n) return true;
        auto part=pending.substr(0,n);pending.erase(0,n);
        return event(reply(J{{"content",part}},nullptr,false),timeout);
    }
};
} // namespace

struct Server::Impl {
    Net net;
    Socket listener;
    Config cfg;
    Str root;
    Tokenizer tokenizer;
    Owner owner;
    int context=0;
    int32_t* positions=nullptr;
    std::vector<std::unique_ptr<Peer>> peers;
    Peer* live=nullptr;
    explicit Impl(const Config& c):cfg(c){}
    void start(const Str& model,int d,int ctx,int32_t* dest,size_t n,uint64_t floor) {
        root=model; context=ctx;positions=dest;
        if (cfg.enabled) {
            check(n>=size_t(ctx) && dest && ctx>8,"positions");
            tokenizer.load(model+"/tokenizer");
            owner.load(cfg,model,d,n,floor);
            peers.resize(owner.count);
        }
        auto at=cfg.listen.rfind(':');
        check(at!=Str::npos && at>0,"listen host");
        auto port=number(cfg.listen.substr(at+1));
        check(port>0 && port<=65535,"TCP port");
        sockaddr_in addr{}; addr.sin_family=AF_INET;addr.sin_port=htons(uint16_t(port));
        Str host=cfg.listen.substr(0,at);
        if (host=="localhost") host="127.0.0.1";
        check(inet_pton(AF_INET,host.c_str(),&addr.sin_addr)==1,"listen IPv4");
        listener.fd=::socket(AF_INET,SOCK_STREAM,IPPROTO_TCP);
        check(listener.fd!=invalid && nonblock(listener.fd) &&
              ::bind(listener.fd,reinterpret_cast<sockaddr*>(&addr),sizeof(addr))==0 &&
              ::listen(listener.fd,SOMAXCONN)==0,"listen failed");
    }
    void drop(size_t i) noexcept {
        auto& peer=peers[i];
        if (!peer) return;
        if (peer->lease) owner.release(*peer->lease);
        if (peer.get()==live) live=nullptr;
        peer.reset();
    }
    ~Impl() { for(size_t i=0;i<peers.size();++i) drop(i); }
    void pump() {
        auto fd=::accept(listener.fd,nullptr,nullptr);
        if (fd!=invalid) {
            if (!nonblock(fd)) closeSock(fd);
            else {
                Socket temp; temp.fd=fd;
                auto fresh=std::make_unique<Peer>();
                fresh->sock.fd=fd;temp.fd=invalid;
                try {
                    check(cfg.enabled,"audio disabled",503);
                    fresh->lease=&owner.claim(fresh->req);
                    size_t i=fresh->req.slot;peers[i]=std::move(fresh);
                } catch (Failure e) { fresh->error(e.status,e.why,cfg.timeout); }
            }
        } else check(again(),"accept",503);
        for (size_t i=0;i<peers.size();i++) {
            if (!peers[i] || peers[i].get()==live) continue;
            auto& t=*peers[i];
            try {
                check(Clock::now()-t.last<std::chrono::milliseconds(cfg.timeout),"request timeout");
                // Limit the poll quantum, not the length of the stream.
                for (int q=0;q<256 && !t.ready;++q) {
                    auto before=t.last; t.step(cfg);
                    if (t.ready) t.render(tokenizer,root,context);
                    if (t.last==before) break;
                }
                if (t.ready && t.sock.dead()) throw Failure{400,"disconnected"};
            } catch (Failure e) {t.error(e.status,e.why,cfg.timeout);drop(i);}
              catch (const std::bad_alloc&) {t.error(503,"allocation",cfg.timeout);drop(i);}
              catch (...) {t.error(400,"malformed audio request",cfg.timeout);drop(i);}
        }
    }
};
Server::~Server(){delete p;}
bool Server::open(const Config& cfg,const Str& model,int d,int ctx,int32_t* dest,size_t n,uint64_t floor) {
    try {
        auto init=std::make_unique<Impl>(cfg);
        init->start(model,d,ctx,dest,n,floor);
        p=init.release();return true;
    } catch (Failure e) {std::fprintf(stderr,"RI791_AUDIO reject=%s\n",e.why);}
      catch (...) {std::fprintf(stderr,"RI791_AUDIO reject=tokenizer_or_allocation\n");}
    return false;
}
bool Server::receive(bool blocking) {
    if (!p || p->live) return false;
    try {
        do {
            p->pump();
            for (auto& t:p->peers) if (t && t->ready && (!p->live || t->req.ticket<p->live->req.ticket)) p->live=t.get();
            if (p->live) return true;
            if (blocking) std::this_thread::sleep_for(1ms);
        } while (blocking);
    } catch (...) {std::fprintf(stderr,"RI791_AUDIO reject=transport_failure\n");}
    return false;
}
bool Server::active() const {return p && p->live;}
bool Server::cancelled() const {return active() && (p->live->failed || p->live->sock.dead());}
const Request& Server::request() const {return p->live->req;}
bool Server::prepare(std::vector<const float*>& rows,void*& ptr) {
    auto& t=*p->live;
    try {
        check(!cancelled() && !p->owner.poisoned && p->owner.room(0),"audio reserve",503);
        t.lease->seal(t.req,p->positions);
        rows=std::move(t.rows);
        t.binding={t.lease,t.req.ticket,t.req.generation,t.req.slot};
        ptr=&t.binding;return true;
    } catch (...) {t.error(503,"audio producer",p->cfg.timeout);return false;}
}
bool Server::token(int id) {
    auto& t=*p->live;
    try {
        if (cancelled() || p->owner.poisoned || id<0 || size_t(id)>=p->tokenizer.pieces.size() || t.lease->placed!=t.req.count) return false;
        // Only the decode owner can poll other connections. Their leases cannot
        // publish positions until this request and its final consumer have drained.
        if ((t.generated&15)==0) p->pump();
        if (!t.emit(p->tokenizer.pieces[id],p->cfg.timeout)) {t.failed=true;return false;}
        return true;
    } catch (...) {t.failed=true;return false;}
}
void Server::finish(const char* reason,bool ok) {
    auto& t=*p->live;
    int ms=p->cfg.timeout;
    if (!ok || t.lease->placed!=t.req.count || p->owner.poisoned) {t.error(503,"audio generation failed",ms);return;}
    try {
        Str stop=t.generated>=t.req.limit?"length":"stop";
        if (reason && Str(reason)=="length") stop="length";
        if (t.stream) {
            if (!t.sent && !t.event(t.reply(J{{"role","assistant"}},nullptr,false),ms)) {t.failed=true;return;}
            if (!t.pending.empty()) t.event(t.reply(J{{"content",t.pending}},nullptr,false),ms);
            if (t.event(t.reply(J::object(),stop,true),ms)) t.sock.sendAll("data: [DONE]\n\n",ms);
        } else if (t.path==Path791::Chat) {
            t.sock.json(200,t.reply(J{{"role","assistant"},{"content",t.text}},stop,true),ms);
        } else t.sock.json(200,J{{"text",t.text},{"usage",{{"prompt_tokens",t.req.ids.size()},
                      {"completion_tokens",t.generated},{"total_tokens",t.req.ids.size()+size_t(t.generated)}}}},ms);
        t.completed=t.sent=true;
    } catch (...) {t.failed=true;}
}
void Server::retire() noexcept {
    if (!active()) return;
    auto& t=*p->live;
    if (!t.completed && !t.failed) t.error(503,"generation interrupted",p->cfg.timeout);
    p->drop(t.req.slot);
}
} // namespace haro::audio::hap1
