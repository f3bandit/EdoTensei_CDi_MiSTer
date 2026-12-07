# Christmas Crisis

## Stutter in the bonus rides

Does it behave like real hardware?
Use 25, 20, 21, 21, 20, 20 on the main menu to activate cheat mode.
Press B1+B2 to activate menu. Press B2 to skip the level until we hit the Bonus Ride after 6 levels.

A recording was done from a real machine and the controls were manually handled to move from left to right constantly.
This challenges the window update.

The recording was then compared against the MPEG stream extracted from `bonusride1.rtf` from the disc.
An image recognition algorithm was used to evaluate pacing and cropping offset to detect movement errors.

### The Rant

There is something that bothered me back then, resulting into a TODO list entry, and still does today.
There is stutter in the footage. There is stutter during gameplay. So, I made an experiment.
I've prepared the original MPEG stream of this cutscene, one recording from my real CD-i and one from the MiSTer.
I tried to aim for zig zag movement all the time without pausing.

Then I've let AI create a tooml which extracts motion and pacing data by correlating both recordings with the original file.
It turns out, there is not stutter according to the algorithms. It knows the footage, I only see what is on screen.
So there is a theory. The game jumps 12 pixels horizontally when panning around.
The footage itself has a lot of panning by itself. So it might be possible that sometimes the panning overlaps
with the movement of the camera in a way that is uncomfortable for humans. 

This phenomenon would be absent in titles like "Lost Ride" since the speed into the driving direction exceeds
the camera pan by magnitudes while the bonus rides of "Christmas Crisis" are very slow in comparsion.


