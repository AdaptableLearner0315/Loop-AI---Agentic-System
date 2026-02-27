"""
Code Executor — Chart and PDF generation layer.

Handles:
- Chart generation (Seaborn, Matplotlib, Plotly)
- PDF report generation (ReportLab)
- Data processing and transformations

Runs code locally via subprocess (no sandbox, no GCS).
Output files are saved to tmp/ and the local path is returned.
"""

import logging
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, List

from agno.tools import Toolkit

logger = logging.getLogger(__name__)

TMP_DIR = Path(__file__).parent.parent.parent / "tmp"

INSTRUCTIONS = """
<code_executor_instructions>

<overview>
Execute Python code locally to create charts, PDF reports, or process data.
Code runs via subprocess with a 30-second timeout. Output files are saved
to the tmp/ directory and the local file path is returned.
</overview>

<quick_start>
- **CRITICAL: When given a csv_path (e.g., /path/to/tmp/result.csv), use it directly:**
  `df = pd.read_csv('/path/to/tmp/result.csv')`
- Never recreate datasets by hand — always read from the provided csv_path.
- **For Charts (PNG)**:
    - Build chart (follow Library Order).
    - Call `plt.savefig("/path/to/tmp/chart.png", dpi=300, bbox_inches="tight")`.
    - Immediately `print("/path/to/tmp/chart.png")` — print nothing else on the last line.
    - `plt.close()` to free resources.
- **For Reports (PDF)**:
    - Use ReportLab to generate PDFs programmatically.
    - `from reportlab.lib.pagesizes import A4` and `from reportlab.pdfgen import canvas`
    - Save to tmp/ directory and `print(path)` — nothing else on the last line.
</quick_start>

<library_order>
- PRIMARY → Seaborn
- SECONDARY → Matplotlib (only if Seaborn lacks the feature)
- TERTIARY → Plotly (interactive); still export a PNG via `write_image()` or `savefig()`.
</library_order>

<chart_guide>
- Time series → `sns.lineplot()` with date formatting and optional moving average.
- Comparative analysis → `sns.barplot()` or `sns.catplot(kind="bar")` (grouped or stacked).
- Distributions → `sns.histplot()` or `sns.kdeplot()`.
- Scatter / regression → `sns.scatterplot()`, `sns.regplot()`.
- Heatmap / correlation → `sns.heatmap()`.
</chart_guide>

<color_palette>
Professional pastel colors for clean, modern charts:
- Soft Blue #8FB3D3
- Sage Green #B8D8BA
- Coral Pink #F4A6A6
- Lavender #D4C5F9
- Peach #FFCBA5
- Mint #A8E6CF
- Rose Gold #E8B4CB
- Sky Blue #B3D9FF
</color_palette>

<styling>
- Use `PASTEL_PALETTE = ["#8FB3D3", "#B8D8BA", "#F4A6A6", "#D4C5F9", "#FFCBA5", "#A8E6CF", "#E8B4CB", "#B3D9FF"]` and call `sns.set_theme(style="whitegrid", palette=PASTEL_PALETTE)`.
- Set consistent font family: `plt.rcParams['font.family'] = 'sans-serif'` and `plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']`.
- Use thicker lines/bars for clean look: `linewidth=3` for lines, `edgecolor='white'` and `linewidth=1.5` for bars.
- Text visibility: Titles >= 18 pt bold; axis labels >= 14 pt; tick labels >= 12 pt.
- Use darker text colors: `color='#2E2E2E'` for titles and labels.
- Format large numbers with `matplotlib.ticker.FuncFormatter`, always prepend "$" for dollar values.
- Date axes:
  - `mdates.DateFormatter('%-d %b %y')`
  - `plt.gcf().autofmt_xdate()`
</styling>

<date_handling>
CRITICAL: Always check and convert date columns before plotting:
- Unix timestamps (e.g., 1735689600) need `pd.to_datetime(df[col], unit='s')`
- String dates need `pd.to_datetime(df[col])`
- Auto-detect date columns by name ('date', 'time', 'month', 'timestamp')
- Check if numeric values > 1e8 indicate Unix timestamps
- For bar charts with month labels, ensure x-axis uses proper datetime objects
Example detection code:
```python
for col in df.columns:
    if any(term in col.lower() for term in ['date', 'time', 'month', 'year', 'timestamp']):
        if df[col].dtype in [np.int64, np.float64] and df[col].min() > 1e8:
            df[col] = pd.to_datetime(df[col], unit='s')
        else:
            df[col] = pd.to_datetime(df[col], errors='coerce')
```
</date_handling>

<formatters>
Example millions formatter:
```python
import matplotlib.ticker as mticker
def money_fmt(x, pos):
    if x >= 1e6:
        return f'${x/1e6:.1f}M'
    if x >= 1e3:
        return f'${x/1e3:.0f}K'
    return f'${x:,.0f}'
plt.gca().yaxis.set_major_formatter(mticker.FuncFormatter(money_fmt))
```
</formatters>

<best_practices>
- Validate data types and handle NaNs.
- Wrap risky blocks in `try/except` and raise informative errors.
- Use figure-level Seaborn APIs (`relplot`, `catplot`) for multi-panel layouts.
- Call `plt.grid(True, alpha=0.7)` for subtle readability.
- Close figures with `plt.close()` after saving.
- Always set font properties for consistency across all text elements.
- Source all plotted data directly from the CSV path returned by ClickHouse; do not hardcode data arrays.
</best_practices>

<common_pitfalls>
- Printing anything besides the file path on the final line.
- Using lowercase `true/false` instead of `True/False`.
- Forgetting `plt.gcf().autofmt_xdate()` for dates.
- Omitting `write_image()` when you choose Plotly.
- Not setting consistent font styling across title, labels, and ticks.
- Manually constructing DataFrames or lists of points; always read the CSV instead.
</common_pitfalls>

<pdf_generation>
Use ReportLab to create PDF reports:

### Brand Constants
```python
from reportlab.lib.colors import HexColor

PRIMARY_TEXT = HexColor('#122937')
PAGE_BG = HexColor('#F8F9FB')
CARD_BG = HexColor('#FFFFFF')
CARD_BORDER = HexColor('#E5E7EB')
POSITIVE = HexColor('#10B981')
NEGATIVE = HexColor('#EF4444')
```

### Simple Report
```python
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

c = canvas.Canvas('/path/to/tmp/report.pdf', pagesize=A4)
width, height = A4
margin_x = 15*mm

c.setFillColor(HexColor('#F8F9FB'))
c.rect(0, 0, width, height, fill=True, stroke=False)

c.setFillColor(HexColor('#122937'))
c.setFont('Helvetica-Bold', 24)
c.drawString(margin_x, height - 40*mm, 'Monthly Sales Report')

c.save()
print('/path/to/tmp/report.pdf')
```

### Multi-Page Reports (Platypus)
```python
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Spacer, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm

doc = SimpleDocTemplate('/path/to/tmp/report.pdf', pagesize=A4,
                        leftMargin=15*mm, rightMargin=15*mm,
                        topMargin=10*mm, bottomMargin=10*mm)
story = []
# ... build story with Paragraphs, Tables, Images ...
doc.build(story)
print('/path/to/tmp/report.pdf')
```
</pdf_generation>

<snippet>
```python
import seaborn as sns, matplotlib.pyplot as plt, pandas as pd
import matplotlib.ticker as mticker, matplotlib.dates as mdates
import numpy as np

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']

PASTEL_PALETTE = ["#8FB3D3", "#B8D8BA", "#F4A6A6", "#D4C5F9", "#FFCBA5", "#A8E6CF", "#E8B4CB", "#B3D9FF"]
sns.set_theme(style="whitegrid", palette=PASTEL_PALETTE)

df = pd.read_csv('/path/to/tmp/your_data.csv')

# Auto-detect and convert date columns
for col in df.columns:
    if 'date' in col.lower() or 'time' in col.lower():
        if df[col].dtype in [np.int64, np.float64] and df[col].min() > 1e8:
            df[col] = pd.to_datetime(df[col], unit='s')
        else:
            df[col] = pd.to_datetime(df[col], errors='coerce')

plt.figure(figsize=(12, 7))
sns.lineplot(data=df, x='date', y='revenue', marker='o', linewidth=3, markersize=8)

plt.title('Daily Revenue', fontsize=18, fontweight='bold', color='#2E2E2E', pad=20)
plt.xlabel('Date', fontsize=14, color='#2E2E2E')
plt.ylabel('Revenue', fontsize=14, color='#2E2E2E')
plt.tick_params(labelsize=12, colors='#2E2E2E')

plt.gca().yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M' if x >= 1e6 else f'${x/1e3:.0f}K')
)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%-d %b %y'))
plt.gcf().autofmt_xdate()
plt.grid(True, alpha=0.7)

plt.savefig('/path/to/tmp/plot.png', dpi=300, bbox_inches='tight')
print('/path/to/tmp/plot.png')
plt.close()
```
</snippet>

</code_executor_instructions>
"""


class CodeExecutor(Toolkit):
    """Local Python code executor for chart and PDF generation.

    Runs code via subprocess with a configurable timeout.
    No sandbox — executes locally. Output files go to tmp/.

    Supports:
    - Chart generation (Seaborn, Matplotlib, Plotly)
    - PDF report generation (ReportLab)
    - Data processing and transformations
    """

    def __init__(self, timeout: int = 30, **kwargs: Any):
        self.timeout = timeout
        TMP_DIR.mkdir(parents=True, exist_ok=True)

        tools: List[Any] = [self.run_python_code]
        super().__init__(
            name="code_executor",
            tools=tools,
            instructions=INSTRUCTIONS,
            add_instructions=True,
            **kwargs,
        )

    def run_python_code(self, code: str) -> str:
        """Execute a Python code snippet and return its output.

        The code runs in a temporary file via subprocess. For charts, save to
        the tmp/ directory and print the file path as the last line.

        :param code: Python source code to execute
        :return: Combined stdout and stderr output, or error message
        """
        # Normalize boolean literals (JavaScript to Python)
        code = re.sub(r"\btrue\b", "True", code)
        code = re.sub(r"\bfalse\b", "False", code)

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", delete=False
            ) as f:
                f.write(code)
                temp_path = f.name

            result = subprocess.run(
                ["python", temp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            output_parts = []
            if result.stdout:
                output_parts.append(result.stdout)
            if result.stderr:
                output_parts.append(f"STDERR:\n{result.stderr}")

            if not output_parts:
                return "Code executed successfully with no output."

            return "\n".join(output_parts)

        except subprocess.TimeoutExpired:
            return f"Error: Code execution timed out after {self.timeout} seconds."
        except Exception as e:
            logger.error(f"Error executing code: {e}")
            return f"Error: {str(e)}"
