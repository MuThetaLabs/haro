// SPDX-License-Identifier: Apache-2.0
#include "haro/kv/pipelined_harow100.hpp"
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <stdexcept>
#include <system_error>
namespace haro::kv::p110 {
namespace {
[[noreturn]] void fail(const char* action) {
    const auto e=GetLastError();
    throw std::system_error(static_cast<int>(e),std::system_category(),action);
}
struct Handle {
    HANDLE value=nullptr;
    Handle()=default;
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle() { if(value && value!=INVALID_HANDLE_VALUE) CloseHandle(value); }
};
class File final : public Reader {
    Handle file_;
    std::array<Handle,32> ready_;
public:
    explicit File(const std::wstring& path) {
        file_.value=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,nullptr);
        if(file_.value==INVALID_HANDLE_VALUE) fail("open unbuffered");
        BY_HANDLE_FILE_INFORMATION info{};
        if(!GetFileInformationByHandle(file_.value,&info)) fail("file attributes");
        constexpr DWORD unsafe=FILE_ATTRIBUTE_SPARSE_FILE | FILE_ATTRIBUTE_COMPRESSED |
            FILE_ATTRIBUTE_ENCRYPTED | FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_DIRECTORY;
        if((info.dwFileAttributes&unsafe) || GetFileType(file_.value)!=FILE_TYPE_DISK)
            throw std::runtime_error("require a materialized regular disk image");
        for(auto& h:ready_) {
            h.value=CreateEventW(nullptr,TRUE,FALSE,nullptr);
            if(!h.value) fail("read event");
        }
    }
    U64 size() const override {
        LARGE_INTEGER size{};
        if(!GetFileSizeEx(file_.value,&size)) fail("file extent");
        return static_cast<U64>(size.QuadPart);
    }
    U32 batch(const Request* req,U32 n,Byte* host,Completion* out,
              const std::atomic_bool& cancelled) override {
        if(!n || n>32 || !req || !host || !out || (reinterpret_cast<std::uintptr_t>(host)&4095u))
            throw std::runtime_error("invalid read buffer or depth");
        std::array<OVERLAPPED,32> io{};
        std::array<HANDLE,32> events{};
        std::array<U32,32> ids{};
        U32 pending=0;
        try {
            for(U32 i=0;i<n;++i) {
                if(cancelled.load()) throw std::runtime_error("cancelled");
                auto& ctx=io[i];
                const auto& r=req[i];
                if((r.disk_offset | r.source | r.wire_bytes)%4096 ||
                   r.source>=capacity || !r.wire_bytes || r.wire_bytes>capacity-r.source)
                    throw std::runtime_error("read range");
                ctx.hEvent=ready_[i].value;
                ctx.Offset=static_cast<DWORD>(r.disk_offset);
                ctx.OffsetHigh=static_cast<DWORD>(r.disk_offset>>32);
                if(!ResetEvent(ctx.hEvent)) fail("reset");
                if(!ReadFile(file_.value,host+r.source,r.wire_bytes,nullptr,&ctx)
                        && GetLastError()!=ERROR_IO_PENDING) fail("submit");
                events[pending]=ctx.hEvent;
                ids[pending++]=i;
            }
            while(pending) {
                if(cancelled.load()) throw std::runtime_error("cancelled");
                DWORD rc=WaitForMultipleObjects(pending,events.data(),FALSE,5);
                if(rc==WAIT_TIMEOUT) continue;
                if(rc>=WAIT_OBJECT_0+pending) fail("wait for read");
                auto k=rc-WAIT_OBJECT_0;
                auto id=ids[k];
                DWORD got=0;
                if(!GetOverlappedResult(file_.value,&io[id],&got,FALSE)) fail("complete read");
                out[n-pending]={req[id],got};
                --pending;
                events[k]=events[pending]; ids[k]=ids[pending];
            }
        } catch(...) {
            for(U32 i=0;i<pending;++i) CancelIoEx(file_.value,&io[ids[i]]);
            for(U32 i=0;i<pending;++i) {
                DWORD bytes=0;
                GetOverlappedResult(file_.value,&io[ids[i]],&bytes,TRUE);
            }
            throw;
        }
        return n;
    }
};
} // namespace
std::unique_ptr<Reader> open_unbuffered(const std::wstring& path) {
    return std::make_unique<File>(path);
}
} // namespace haro::kv::p110
#endif
