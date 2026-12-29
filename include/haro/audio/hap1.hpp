#pragma once
#include <cstdint>
#include <cstddef>
#include <climits>
#include <string>
#include <vector>

namespace haro::audio::hap1 {
struct Config {
    std::string listen,pack;
    bool enabled=false, reference=false;
    int samples=480000, slots=2, meta=65536, timeout=30000;
    unsigned seen=0;

    static unsigned option(const std::string& k) {
        return k=="--native-http"?1:k=="--audio-pack"?2:k=="--audio-pcm"?4:
               k=="--audio-samples"?8:k=="--audio-slots"?16:k=="--audio-meta-bytes"?32:
               k=="--audio-timeout-ms"?64:k=="--audio-reference-d2d"?128:0;
    }
    bool set(const std::string& k,const std::string& v) {
        unsigned bit=option(k);
        if (!bit || (seen&bit) || v.empty()) return false;
        seen|=bit;
        if (bit==1) listen=v;
        else if (bit==2) pack=v;
        else if (bit==4 || bit==128) {
            if (v!="0" && v!="1") return false;
            (bit==4?enabled:reference)=v=="1";
        } else {
            int n=0;
            for (char c:v) {
                if (c<'0'||c>'9'||n>(INT_MAX-(c-'0'))/10) return false;
                n=n*10+c-'0';
            }
            if (!n) return false;
            (bit==8?samples:bit==16?slots:bit==32?meta:timeout)=n;
        }
        return true;
    }
    bool valid() const {
        return samples>=400 && (enabled==!pack.empty()) && (!reference||enabled) &&
               (!listen.empty() || (!enabled && !(seen&120)));
    }
};
struct Request {
    std::vector<int64_t> ids;
    int limit=0, pos=-1, count=0;
    uint64_t generation=0, ticket=0;
    size_t slot=0;
};
class Server {
    struct Impl;
    Impl* p=nullptr;
public:
    Server()=default;
    Server(const Server&)=delete;
    Server& operator=(const Server&)=delete;
    ~Server();
    bool open(const Config&,const std::string&,int,int,int32_t*,size_t,uint64_t);
    bool receive(bool);
    bool active() const;
    bool cancelled() const;
    const Request& request() const;
    bool prepare(std::vector<const float*>&,void*&);
    bool token(int);
    void finish(const char*,bool);
    void retire() noexcept;
};
bool inject(void*,int64_t,int64_t,int64_t,float*,void*);
#ifndef HARO_R7F_NATIVE_AUDIO
inline Server::~Server()=default;
inline bool Server::receive(bool) { return false; }
inline bool Server::active() const { return false; }
inline bool Server::cancelled() const { return false; }
inline const Request& Server::request() const { static const Request empty; return empty; }
inline bool Server::prepare(std::vector<const float*>&,void*&) { return false; }
inline bool Server::token(int) { return false; }
inline void Server::finish(const char*,bool) {}
inline void Server::retire() noexcept {}
#endif
} // namespace haro::audio::hap1
