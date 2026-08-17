# Sample data

`synthetic_test.mp4` is included so the project runs immediately after
cloning, with no external download: it's a generated clip (a real bus photo
composited onto a plain background, animated sliding across the frame) used
throughout this project's own testing — it's not a stand-in for real
traffic, just a zero-setup way to confirm your install works:

```bash
python main.py --source sample_data/synthetic_test.mp4 --line-orientation vertical --line-position 0.5
```

## Testing on real traffic footage

For a real demo (and for anything you'd screenshot for a CV/portfolio),
swap in actual traffic footage:

- Film 20-30 seconds yourself on a phone from a window or overpass overlooking a road
- Or use a royalty-free clip from a stock video site (Pexels, Pixabay, Coverr all have free traffic/street clips)
- Or grab a short segment from a public traffic camera / DOT feed, where available in your area

Then run:

```bash
python main.py --source your_clip.mp4 --line-orientation horizontal --line-position 0.6
```

Tips for picking `--line-position` and `--line-orientation`:
- Use `horizontal` for footage looking down a road (vehicles moving toward/away from camera)
- Use `vertical` for footage looking across a road (vehicles moving left/right)
- Place the line where vehicles are clearly separated and not overlapping — usually somewhere in the middle third of the frame, not right at the edge
