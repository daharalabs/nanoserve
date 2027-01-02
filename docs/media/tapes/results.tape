# Records docs/media/results.gif: the headline section of docs/RESULTS.md, as bench.report renders
# it from the committed A100 result files.
#
#   vhs docs/media/tapes/results.tape        (from the repository root)
#
# Needs vhs, ffmpeg and ttyd and the repository's uv environment. It needs no network, no weights
# and no secret. The visible part is one command and its real output: load_results reads every
# JSON file in bench/results/, render_results_md turns them into the Markdown of docs/RESULTS.md,
# and the command prints its Headline section (from "## Headline" up to "## SLO"), wrapping the
# prose at 140 columns. Every figure on screen comes from the JSON files. Nothing is added to the
# output and the recording shows no figure of its own.

Output docs/media/results.gif

Set Shell "bash"
Set FontFamily "Menlo"
Set FontSize 13
Set Width 1200
Set Height 540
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
Type `from bench.report import load_results, render_results_md` Enter
Type `t = render_results_md(load_results(Path('bench/results')))` Enter
Type `print(t[t.index('## Headline'):t.index('## SLO')])" | fold -s -w 140` Enter

# The last sentence of the section.
Wait+Screen@60s /not a separate measurement/
Sleep 8s
