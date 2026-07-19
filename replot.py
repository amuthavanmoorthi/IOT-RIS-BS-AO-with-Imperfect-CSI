# Re-render the paper figures from the stored results in baseline_result/
# WITHOUT re-running any optimization.
#
#     python replot.py            -> plot from the JSON results
#     python replot.py csv        -> plot from the CSV results
#
# Both formats hold the same numbers and can be edited by hand; whichever
# you point at is what gets drawn. Edit the render_* functions in plots.py
# to change the styling.

import sys
import plots

if __name__ == "__main__":
    source = sys.argv[1].lower() if len(sys.argv) > 1 else "json"
    if source not in ("json", "csv"):
        sys.exit("usage: python replot.py [json|csv]")
    plots.render_all(source)
    print(f"\nRe-plotted from stored {source.upper()} data in", plots.OUT)
