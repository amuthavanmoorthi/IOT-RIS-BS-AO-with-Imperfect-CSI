# Re-render the SCA-FP figures from the stored results WITHOUT re-running
# any optimization.
#
#     python replot.py                     -> JSON data, PNGs next to it
#     python replot.py csv                 -> CSV data
#     python replot.py json styled         -> PNGs into SCA-FP/styled/
#                                             (data folder untouched -- use
#                                             this to try a new plot style)

import os, sys
import plots

if __name__ == "__main__":
    source = sys.argv[1].lower() if len(sys.argv) > 1 else "json"
    if source not in ("json", "csv"):
        sys.exit("usage: python replot.py [json|csv] [output-folder-name]")
    if len(sys.argv) > 2:
        plots.PNG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     sys.argv[2])
    plots.render_all(source)
    print(f"\nRe-plotted from stored {source.upper()} data -> {plots.PNG_DIR}")
