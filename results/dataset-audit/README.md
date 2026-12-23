# Dataset audit: reuploaded footage

The license filter trusts the CC BY label on each YouTube video. A label is only valid if the uploader owns what
they label, so this audit looked for clips whose face comes from footage someone else filmed. Done on 23 Dec 2026.

## Method

1. **Every channel by eye.** One frame from each of the 341 channels, looking for TV studios, film scenes, press
   conferences, sports broadcasts, screenshots and photos.
2. **YouTube details.** Title, channel, description and current license for 472 of the 493 source videos (YouTube
   rate limited the last 21, which were judged from their titles). All 472 are still CC BY.
3. **Rules.** Descriptions that link a full or original version elsewhere, credit other footage, carry a fair use
   or copyright disclaimer, or name a broadcaster, plus compilation, reaction and debate titles. 93 videos matched,
   mostly harmlessly (parliament debates, "Spain vs Mexico on food").
4. **Every clip of every suspect.** A frame from each of 194 clips across 41 channels. A reaction or review
   channel is fine when the clip shows the host, and not when it shows the footage being reviewed.

## Result

78 clips from 27 videos on 20 channels show footage filmed by someone else. They are listed with reasons in
[`removals.json`](removals.json).

| Split | Clips | Doubtful | Left |
| --- | --- | --- | --- |
| Train | 1,800 | 71 | 1,729 |
| Validation | 62 | 1 | 61 |
| Test | 61 | 6 | 55 |

| Channel | Clips | What the clips show |
| --- | --- | --- |
| Nick Smith NBA | 15 | NBA game footage and photos |
| Cinema Nippon | 11 | film footage and interviews with directors |
| Empressive | 7 | Red Table Talk footage and celebrity photos |
| Sempose Fitness | 5 | a university basketball press conference |
| Mixed Ice Media | 5 | Instagram lives and music videos of other people |
| Vladimir / Modern Talking | 5 | a 1998 German TV talk show |
| GlobalGrindTV | 4 | a film press junket interview |
| Tea & Clickbait | 4 | TV and other footage under cartoon overlays |
| Women For Justice | 4 | C-SPAN footage of a congressional hearing |
| World's Best Videos | 4 | photos and videos of a social media celebrity |
| Smile 2 Jannah | 2 | a compilation of a debate filmed by another channel |
| Famous Entertainment | 2 | celebrity photos |
| FocusPulling | 2 | an excerpt from a Conan O'Brien show |
| cuma yucel | 2 | Dakar Rally TV footage |
| Civil Disturbia | 1 | Kremlin footage of a speech |
| SL Movieplus | 1 | TV series footage |
| Adam Does Movies, Lovelyti TV, ScubaJoffrey, Trin Lovell | 1 each | a film scene, celebrity photo, stock image or app screenshot in an otherwise original video |

## Checked and kept

- **Official channels of broadcasters, clubs and governments** that own what they film: NBC News, FOX Sports,
  MTV UK, SHOWTIME, Real Madrid, New Japan Pro Wrestling, NewsClick, VPRO, the Scottish Parliament, the World
  Economic Forum, PMO India and others.
- **Reaction and commentary channels where every clip shows the host:** Brad Mondo, Philip DeFranco, Willie D Live,
  Kickin it with Ross, Zach Pope, Easy Jokes and others.
- **PM Canada 23 Archives** (7 clips of Justin Trudeau) looks like the government archive of the channel of the former
  prime minister, but this could not be confirmed.

## Effect on the published scores

Leaving the 6 doubtful test clips out of the 40 scored ones changes no ranking. On the remaining 34 clips:

| Method | LPIPS (40 clips) | LPIPS (34 clips) | Identity (34 clips) |
| --- | --- | --- | --- |
| Degraded input | 0.275 | 0.281 | 0.925 |
| KEEP (VFHQ) | 0.156 | 0.149 | 0.838 |
| Lightricks Restore | 0.144 | 0.139 | 0.908 |
| This LoRA, step 3000 | 0.113 | 0.112 | 0.931 |

## Limits

- Judged by eye and from public descriptions. A channel can own footage that looks borrowed, or the other way round.
- Only the face in each clip was checked, not the rest of the video.
- One frame per clip. A clip that cuts to other footage partway through could be missed.
