// Write a real private delta, release the live session, then remount that
// exact byte sequence as an ancestor of a stock-size tip. Only the large
// immutable base and subsequent extension use virtual backing.
struct FileImage final : Backing {
    const Bytes file;
    explicit FileImage(Bytes image):file(std::move(image)){}
    U64 size() const override {return file.size();}
    bool covered(U64 pos,U64 n) const override {return pos<=size() && n<=size()-pos;}
    std::size_t read(U64 pos,Byte* dst,std::size_t n) const override {
        if(!covered(pos,n)) return 0;
        std::memcpy(dst,file.data()+pos,n);
        return n;
    }
};
struct MemorySink final : w::Sink {
    Bytes file;
    explicit MemorySink(U64 n) {file.reserve(n);}
    void header(const Header& h) override {file.assign(h.begin(),h.end());}
    void copy(w::Source& s,U64 offset,U64 count) override {
        auto at=file.size();
        file.resize(at+count);
        OK(s.read_at(offset,file.data()+at,count)==count);
    }
    void zeros(U64 n) override {file.insert(file.end(),n,0);}
};
struct CurrentMeta final : w::Source {
    Session& session;
    const Shape tip;
    CurrentMeta(Session& live,U64 n):session(live),tip(shape(n)){}
    U64 size() const override {return tip.host_meta;}
    std::size_t read_at(U64 p,Byte* to,std::size_t n) override {
        if(p>size() || n>size()-p) return 0;
        std::memset(to,0,n);
        if(p<=256 && 256-p<n) to[256-p]=session.gdn()[0];
        const auto root=w::common_bytes+w::hot_stride;
        if(p<=root && root-p<n) to[root-p]=session.roots(3)[0];
        return n;
    }
};
void remount_delta() {
    const auto b=root(262144),d=child(b,b.stop+64),tip=child(d,1048576);
    const auto parent=std::make_shared<const Segment>(b),end=std::make_shared<const Segment>(tip);
    std::shared_ptr<const FileImage> delta;
    Mounts mounts([&](const Certificate& c) {
        const auto matches=[&](const Node& n,const Backing* file) {
            return file && c.extent.get()==file && c.node.binding==bind && c.node.wire()==n.wire()
                && c.side.ticket==external(n).ticket && c.side.pending==23;
        };
        return matches(b,parent.get()) || matches(d,delta.get()) || matches(tip,end.get());
    });
    mounts.mount({b,external(b),parent},{});
    {
        View a(mounts,b.key,41,bind,{});
        Session working(a);
        working.gdn()[0]=182;working.roots(3)[0]=193;
        CurrentMeta meta(working,d.stop);
        for(U32 l=3;l<40;l+=4) working.append(l,d.first(),Bytes(36864,Byte(l+8)));
        MemorySink target(d.bytes());
        working.seal(a,d,external(d),meta,target);
        OK(target.file.size()==d.bytes());
        delta=std::make_shared<const FileImage>(std::move(target.file));
    }
    OK(delta->file[256+256]==182 && delta->file[256+w::common_bytes+w::hot_stride]==193);
    mounts.mount({d,external(d),delta},{});
    REJECT(View(mounts,d.key,42,bind,{}));
    mounts.mount({tip,external(tip),end},{});
    {
        View live(mounts,tip.key,42,bind,{});
        const auto layout=w::layout(live.side().ticket);
        for(U32 l=3;l<40;l+=4) {
            Bytes page(36864);
            const auto pos=layout.raw(tip.medium,l,U32(d.first()));
            OK(live.read_at(pos,page.data(),page.size())==page.size() && page==Bytes(36864,Byte(l+8)));
        }
        mounts.close(tip.key);
        OK(!mounts.evict(tip.key));
    }
    mounts.close(d.key);mounts.close(b.key);
    OK(!mounts.evict(b.key) && !mounts.evict(d.key));
    OK(mounts.evict(tip.key) && mounts.evict(d.key) && mounts.evict(b.key));
}
