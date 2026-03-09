from xhtml2pdf import pisa

def convert_html_to_pdf(source_html, output_filename):
    # open output file for writing (truncated binary)
    with open(output_filename, "w+b") as result_file:
        # read the text from html file
        with open(source_html, "r", encoding="utf-8") as f:
            html = f.read()
        
        # add some basic CSS for better rendering
        html = f"""
        <style>
            body {{ font-family: Helvetica, Arial, sans-serif; padding: 20px; }}
            h1 {{ color: #2c3e50; text-align: center; }}
            h2 {{ color: #34495e; border-bottom: 2px solid #ecf0f1; padding-bottom: 5px; }}
            h3 {{ color: #16a085; }}
            p, li {{ line-height: 1.5; font-size: 14px; margin-bottom: 10px; }}
            ul {{ margin-bottom: 15px; margin-left: 20px; }}
        </style>
        """ + html
        
        # convert HTML to PDF
        pisa_status = pisa.CreatePDF(
            html,           # the HTML to convert
            dest=result_file # file handle to receive result
        )

    # return False on success and True on errors
    return pisa_status.err

if __name__ == "__main__":
    if convert_html_to_pdf("Process_Explanation.html", "Process_Explanation.pdf") == 0:
        print("Successfully created Process_Explanation.pdf")
    else:
        print("Failed to create PDF")
