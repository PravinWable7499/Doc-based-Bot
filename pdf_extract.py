"""PDF madhun text kadhto, vegla process madhe (server halat nahi, ani cancel kele ki lagech band hoto).

Vapar:   python pdf_extract.py input.pdf output.json
Stdout:  ENGINE <name>  |  PROGRESS <done> <total>  |  OK  |  ERR <code>

Fast engine: pypdfium2 (pip install pypdfium2). Nasel tar pypdf (slow pan chalto).
Zabardasti pypdf pahije asel tar:  set PDF_ENGINE=pypdf
"""
import json
import os
import sys


def pages_pdfium(path):
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    n = len(pdf)

    def gen():
        for i in range(n):
            text = ""
            page = pdf[i]
            try:
                tp = page.get_textpage()
                try:
                    text = tp.get_text_range()
                finally:
                    tp.close()
            except Exception:
                text = ""                      # ek kharab page poora PDF thambvat nahi
            finally:
                page.close()
            yield text.replace("\r\n", "\n").replace("\r", "\n")

    return n, gen()


def pages_pypdf(path):
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        reader.decrypt("")
    n = len(reader.pages)

    def gen():
        for i in range(n):
            try:
                yield reader.pages[i].extract_text() or ""
            except Exception:
                yield ""

    return n, gen()


def open_pages(path):
    if os.getenv("PDF_ENGINE", "").lower() != "pypdf":
        try:
            n, it = pages_pdfium(path)
            return "pdfium", n, it
        except ImportError:
            pass
        except Exception:
            pass                               # pdfium ne ughadla nahi: pypdf try kara
    n, it = pages_pypdf(path)
    return "pypdf", n, it


def main():
    path, out = sys.argv[1], sys.argv[2]
    try:
        engine, n, pages_iter = open_pages(path)
    except Exception:
        print("ERR unreadable_pdf", flush=True)
        return 1
    print("ENGINE", engine, flush=True)

    pages, seen = [], 0
    for i, text in enumerate(pages_iter):
        text = text.strip()
        pages.append(text)
        seen += len(text)
        if i % 10 == 0 or i == n - 1:
            print("PROGRESS", i + 1, n, flush=True)
        if i == 29 and n > 30 and seen < 100:
            print("ERR no_text", flush=True)  # scanned (photo) PDF: sagle pages vachat basnyat arth nahi
            return 1

    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(pages, f)
    os.replace(tmp, out)
    print("OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())