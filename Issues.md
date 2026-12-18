# Issues to be fixed

- Current way of transcribing takes too long, time for response needs to be cut down to an amount a user would wait, 10 seconds at most for a video less than 1 GB
- should be able to support larger videos when on a railway cloud with 8 GB of RAM and 2 vCPU.
- Currently costs too much to have on continuously, so needs to be serverless, make it so while resting it doesn't cost
- Visuals of the video aren't properly rated, so make it so a few screenshots of the video are inspected and an overall quality check is done(blurry, unfocuses, shaky, etc.)
- Audio is too lenient, if the mic quality is legiable, but has a lot of background noise it's still considered good.
- Fallbacks, on errors system should not crash, but tell the user what went wrong
- Multiple users handling, we have a system that handles this currently, but it's bare bones instead make sure the system
  - handles multiple user requests at once if it can
  - maintains a priority queue(based on sizes)
  - supports being sent the review via email later if the video is above a certain threshold(whatever will take more than 30 seconds to process)
- Youtube video link input, there should be another way to rate which is via youtube link. The AI will then rate the youtube video(these are more costly because it requires downloading the video(to my knowledge))
- The LLM rating doesn't always follow the prompt and the system gives incorrect ratings due to being unable to parse correctly. Make sure it properly rates 9/10 times(that aren't due to rate limiting)

# Testing

To test the system I have provided a few videos in ./test videos
<br>
Use all of these videos as an indictor of performance based on their size and length
<br>
The ratings I will test more indepth myself for the video and audio
