# Records docs/media/results-mac.gif: the sweep table of the committed Apple M6 result, as
# bench.report renders it.
#
#   vhs docs/media/tapes/results-mac.tape        (from the repository root)
#
# Needs vhs, ffmpeg and ttyd and the repository's uv environment. It needs no network, no weights
# and no secret. The visible part is one command and its real output: load_results reads every
# JSON file in bench/results/ (today one file, the Apple M6 run), render_results turns it into
# Markdown, and the command prints the sweep section of that Markdown (from "Run:" up to the
# closing details tag) and wraps the long lines at 108 columns. Every figure on screen comes from the JSON
# file. Nothing is added to the output and the recording shows no figure of its own.

Output docs/media/results-mac.gif

Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 16
Set Width 1200
Set Height 600
Set Padding 20
Set Theme "Catppuccin Mocha"
Set Framerate 25
Set TypingSpeed 4ms

Hide
Type "export PS1='$ ' BASH_SILENCE_DEPRECATION_WARNING=1" Enter
Type "clear" Enter
Show

Set TypingSpeed 25ms
Sleep 1s
Type `uv run python -c "` Enter
Type `from pathlib import Path` Enter
Type `from bench.report import load_results, render_results` Enter
Type `t = render_results(load_results(Path('bench/results')))` Enter
Type `print(t[t.index('Run:'):t.index('</details>')])" | fold -s -w 108` Enter

# The last line of the sweep section.
Wait+Screen@60s /Failures: inf/
Sleep 8s
