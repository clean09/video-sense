# video-sense

Claude cannot play a video. With video-sense it can still tell you how a video moves, sounds and feels: the tool measures the video on your computer, and this plugin teaches Claude how to read the result.

**This plugin holds the instructions only. You also need the video-sense tool**, a free open source program (MIT license). How to install it: [video-sense on GitHub](https://github.com/clean09/video-sense#install-as-a-skill). Without the tool, Claude will tell you that it is missing and stop.

## What you can ask

- "Watch this reel and tell me what makes it feel fast."
- "Do the cuts in edit.mp4 land on the beat? Which ones are off, and by how much?"
- "This clip looks like plain noise. Is anything hidden in it?"

## What happens

1. Claude runs the installed tool on your video file or link.
2. The tool measures cuts, camera, motion, beat, music sections, speech and on-screen text, and saves a report with pictures.
3. Claude reads the report, looks at the pictures and describes the video. It keeps apart what was measured, what it recognised and what it interprets.

It needs a place where Claude can run local commands, such as Claude Code. It works best with short videos; above 15 minutes the tool stops unless you allow it.

## Privacy

The plugin collects nothing and has no server. The tool measures on your own computer. If you give it a link, it downloads that video from its platform and keeps it on your computer, together with its description and the name of its creator, until you delete it. Claude reads the report and the pictures as part of your conversation. The full list of what the tool runs, downloads and stores is in the [privacy section](https://github.com/clean09/video-sense#privacy-what-it-runs-downloads-and-sends).

Questions or problems: [open an issue](https://github.com/clean09/video-sense/issues).
