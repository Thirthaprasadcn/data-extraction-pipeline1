import tempfile
import os
import zlib

content = "Hello world from chapter one."
stream_content = ("BT\n/F1 12 Tf\n72 720 Td\n(" + content + ") Tj\nET\n").encode("latin-1")
compressed = zlib.compress(stream_content)
stream_len = len(compressed)

objects = []
objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
objects.append(
    b"3 0 obj\n"
    b"<< /Type /Page /Parent 2 0 R\n"
    b"   /MediaBox [0 0 612 792]\n"
    b"   /Contents 4 0 R\n"
    b"   /Resources << /Font << /F1 5 0 R >> >> >>\n"
    b"endobj\n"
)
obj4 = (
    "4 0 obj\n<< /Length " + str(stream_len) + " /Filter /FlateDecode >>\nstream\n"
).encode("latin-1") + compressed + b"\nendstream\nendobj\n"
objects.append(obj4)
objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

header = b"%PDF-1.4\n"
body = b""
offsets = []
pos = len(header)
for obj in objects:
    offsets.append(pos)
    body += obj
    pos += len(obj)

xref_pos = len(header) + len(body)
xref = "xref\n0 " + str(len(objects) + 1) + "\n0000000000 65535 f \n"
for off in offsets:
    xref += f"{off:010d} 00000 n \n"
trailer = (
    "trailer\n<< /Size " + str(len(objects) + 1) + " /Root 1 0 R >>\nstartxref\n"
    + str(xref_pos) + "\n%%EOF\n"
)
pdf_bytes = header + body + xref.encode("latin-1") + trailer.encode("latin-1")

tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
tmp.write(pdf_bytes)
tmp.close()

from pdfminer.high_level import extract_text
text = extract_text(tmp.name)
print("text:", repr(text[:100]))
print("has text:", bool(text.strip()))
os.unlink(tmp.name)
