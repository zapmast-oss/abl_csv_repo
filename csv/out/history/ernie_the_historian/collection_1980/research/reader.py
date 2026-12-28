"""Render the small Markdown subset used by this local collection into its offline reader."""
import os
import posixpath
import re
from html import escape
from urllib.parse import quote
from common import ROOT,EDITION,ED,PILOT

def render_all():
    files={}
    for folder in ("features","franchises","seasons","rushmore","cards","games"):
        paths=sorted((ROOT/folder).glob("*.md")) or sorted((EDITION/folder).glob("*.md"))
        for p in paths:files[folder+"/"+p.name]=p
    for n in ("README.md","INTRODUCTION.md","BRIEFING.md","METHODOLOGY.md"):
        files[n]=ROOT/n if (ROOT/n).exists() else EDITION/n
    for base,folder in ((ED,"../edition_v2"),(PILOT,"../pilot_v1")):
        for p in sorted((base/"articles").glob("*.md")):files[folder+"/articles/"+p.name]=p
    links={}
    def render(key,p):
        def inline(s):
            links.clear()
            def link(m):
                label,target=m.groups()
                file,_,anchor=target.partition("#")
                f=posixpath.normpath(posixpath.join(posixpath.dirname(key),file)) if file else key
                url=("#read/"+quote(f,safe="/.")+("!"+quote(anchor) if anchor else "")) if f in files else f+("#"+anchor if anchor else "")
                if f=="browse.html":url="#search"
                tag=f"LINKTOKEN{len(links)}END"
                links[tag]='<a href="'+escape(url,quote=True)+'">'+escape(label.replace("**",""))+'</a>'
                return tag
            s=re.sub(r"\[([^\]]+)\]\(([^)]+)\)",link,s)
            s=escape(s)
            s=re.sub(r"\*\*(.+?)\*\*",r"<strong>\1</strong>",s)
            s=re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)",r"<em>\1</em>",s)
            tick=chr(96);s=re.sub(tick+"([^"+tick+"]+)"+tick,r"<code>\1</code>",s)
            return re.sub(r"LINKTOKEN\d+END",lambda m:links[m[0]],s)
        out=[];table=False;listing=False;block=False
        for line in p.read_text(encoding="utf8").splitlines()+[""]:
            if line.startswith(chr(96)*3):
                out.append("</code></pre>" if block else "<pre><code>");block=not block;continue
            if block:out.append(escape(line)+"\n");continue
            if table and not line.startswith("|"):out.append("</table></div>");table=False
            if listing and not line.startswith("- "):out.append("</ul>");listing=False
            if not line.strip():continue
            if line.startswith("|"):
                cells=[c.strip() for c in line.strip().strip("|").split("|")]
                if all(re.fullmatch(r"[-: ]+",s) for s in cells):continue
                tag="td" if table else "th"
                if not table:out.append('<div class="scroll"><table>');table=True
                out.append("<tr>"+"".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells)+"</tr>")
            elif line.startswith("- "):
                if not listing:out.append("<ul>");listing=True
                out.append("<li>"+inline(line[2:])+"</li>")
            elif re.fullmatch(r'<a id="[a-z0-9-]+"></a>',line):out.append(line)
            elif re.match(r"^#{1,5} ",line):
                h,s=line.split(" ",1);out.append(f"<h{len(h)}>{inline(s)}</h{len(h)}>")
            else:out.append("<p>"+inline(line)+"</p>")
        return "".join(out)
    return {k:render(k,p) for k,p in files.items()}

