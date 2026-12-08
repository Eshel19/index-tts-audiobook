"""Add an illustrated PDF's cover and chapter pictures to a finished M4B.

    python tools/add_m4b_art.py illustrated.pdf book.m4b out.m4b

Audio is stream-copied. Adds (1) the PDF's first-page picture as cover art and
(2) a QuickTime chapter-image track: one picture per chapter (the chapter's
first illustration, else the cover). ffmpeg cannot link such a track to the
audio, so the audio track's 'tref/chap' box is patched afterwards.
"""
import json, os, re, shutil, struct, subprocess, sys, tempfile
import pypdf
from PIL import ImageOps


def norm(s):
    return re.sub(r"[^0-9a-z]+", "", s.lower())


def pdf_pictures(path):
    """cover bytes, {normalised chapter title: [jpeg bytes]} from pictures actually drawn."""
    r = pypdf.PdfReader(path)
    marks = [(r.get_destination_page_number(o), str(o.title)) for o in r.outline if not isinstance(o, list)]
    cover, chapters = None, {}
    for i, page in enumerate(r.pages):
        contents = page.get_contents()
        for operands, op in (contents.operations if contents is not None else []):
            if op != b"Do":
                continue
            name = str(operands[0])
            if page["/Resources"]["/XObject"][name].get_object().get("/Subtype") != "/Image":
                continue
            img = page.images[name].image.convert("RGB")
            if cover is None and i == 0:
                cover = img
                continue
            title = next((t for p, t in reversed(marks) if p <= i), None)
            if title:
                chapters.setdefault(norm(title), []).append(img)
    return cover, chapters


def boxes(buf, start, end):
    while start < end:
        size, kind = struct.unpack(">I4s", buf[start:start + 8])
        if size < 8:
            raise ValueError(f"unsupported box {kind} size {size}")
        yield kind, buf[start + 8:start + size]
        start += size


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def patch_moov(payload):
    tracks = []
    for kind, data in boxes(payload, 0, len(payload)):
        if kind == b"trak":
            sub = list(boxes(data, 0, len(data)))
            tkhd = next(d for k, d in sub if k == b"tkhd")
            mdia = next(d for k, d in sub if k == b"mdia")
            hdlr = next(d for k, d in boxes(mdia, 0, len(mdia)) if k == b"hdlr")
            tracks.append((hdlr[8:12], struct.unpack(">I", tkhd[20 if tkhd[0] else 12:][:4])[0]))
    video = [tid for h, tid in tracks if h == b"vide"]
    assert len(video) == 1, f"expected one picture track, got {tracks}"
    out, it = b"", iter(tracks)
    for kind, data in boxes(payload, 0, len(payload)):
        if kind == b"trak":
            handler, _ = next(it)
            new = b""
            for k, d in boxes(data, 0, len(data)):
                if k == b"tref" and handler == b"soun":
                    refs = [(rk, rd + struct.pack(">I", video[0]) if rk == b"chap" else rd)
                            for rk, rd in boxes(d, 0, len(d))]
                    assert any(rk == b"chap" for rk, _ in refs), "audio has no chapter track"
                    d = b"".join(box(rk, rd) for rk, rd in refs)
                elif k == b"tref" and handler == b"vide":
                    continue
                elif k == b"tkhd" and handler == b"vide":
                    d = d[:3] + bytes([d[3] & ~1]) + d[4:]  # disabled: never played as a video
                new += box(k, d)
            data = new
        out += box(kind, data)
    return out


def link_chapter_pictures(path):
    with open(path, "r+b") as f:
        size, pos, moov = os.path.getsize(path), 0, None
        while pos < size:
            f.seek(pos)
            n, kind = struct.unpack(">I4s", f.read(8))
            if n == 1:
                n = struct.unpack(">Q", f.read(8))[0]
            if kind == b"moov":
                moov = (pos, n)
            pos += n
        # moov must be last, so resizing it cannot move the audio data
        assert moov and moov[0] + moov[1] == size, "moov is not at the end of the file"
        f.seek(moov[0] + 8)
        new = box(b"moov", patch_moov(f.read(moov[1] - 8)))
        f.seek(moov[0])
        f.write(new)
        f.truncate()


def read_chapters(src):
    return json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", src],
                                     capture_output=True, check=True).stdout)["chapters"]


def add_art(src, dst, cover, pictures):
    """cover: PIL image; pictures: one PIL image or None (= cover) per chapter of src."""
    info = read_chapters(src)
    assert len(info) == len(pictures), "one picture slot per chapter"
    cover = cover.convert("RGB")
    cover.thumbnail((1920, 1920))
    cover = ImageOps.pad(cover, (cover.width // 2 * 2, cover.height // 2 * 2))
    tmp = tempfile.mkdtemp()
    try:
        cover_path = os.path.join(tmp, "cover.jpg")
        cover.save(cover_path, quality=95)
        lines = ["ffconcat version 1.0"]
        for k, (ch, img) in enumerate(zip(info, pictures)):
            img = cover if img is None else img.convert("RGB")
            if img.size != cover.size:  # one track = one picture size; keep proportions
                img = ImageOps.pad(img, cover.size)
            img.save(os.path.join(tmp, f"c{k:03d}.jpg"), quality=95)
            lines += [f"file c{k:03d}.jpg", f"duration {float(ch['end_time']) - float(ch['start_time']):.3f}"]
        last = float(info[-1]["end_time"]) - float(info[-1]["start_time"])
        lst = os.path.join(tmp, "list.txt")
        with open(lst, "w") as f:
            f.write("\n".join(lines) + "\n")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src, "-f", "concat", "-safe", "0",
                        "-i", lst, "-i", cover_path, "-map", "0:a", "-map", "1:v", "-map", "2:v", "-map_metadata", "0",
                        "-map_chapters", "0", "-c", "copy",
                        # concat gives the last picture no duration; make it last its whole chapter
                        "-bsf:v:0", f"setts=duration=if(eq(N\,{len(info) - 1})\,{last:.3f}/TB\,DURATION)",
                        "-disposition:v:0", "0", "-disposition:v:1", "attached_pic",
                        "-f", "mp4", dst], check=True)
        link_chapter_pictures(dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main(pdf, src, dst):
    cover, pics = pdf_pictures(pdf)
    if cover is None:
        sys.exit("no cover picture on page 1")
    titles = [ch["tags"]["title"] for ch in read_chapters(src)]
    for t in titles:
        print(f"  {t:<48} {'illustration' if norm(t) in pics else 'cover'}")
    for key in set(pics) - {norm(t) for t in titles}:
        print("  (no such chapter in this audiobook, picture not used:", key + ")")
    add_art(src, dst, cover, [pics[norm(t)][0] if norm(t) in pics else None for t in titles])


if __name__ == "__main__":
    main(*sys.argv[1:4])
