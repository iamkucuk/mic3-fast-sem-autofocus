
# Challenge 3.25 SEM-FASTGym: two-minute video script

Target runtime: 120 seconds (5 timed segments, hard cap 2:15).

## Segment 1 (0:00-0:20): The focusing dose problem
Visual cue: First 20 seconds (0:00-0:20) of the working demo capture clip showing three live closed-loop 50-frame episodes on unmodified Hitachi SU7000 Volume 25 micrographs (leave-session-out jump network followed by local sharpness polish).

> Every scanning electron microscope image taken during focusing adds beam dose and time. I built a physics-guided autofocus system for the zero-lag SEM-FASTGym benchmark. Here on real Volume twenty-five micrographs, a jump network and local sharpness polish converge within fifty frames.

## Segment 2 (0:20-0:50): System architecture and what is new
Visual cue: Figure 1 (paper-style visual pipeline with real Volume 31 thumbnails for raw input, polar Fourier spectral ratio with colorbar, 2D projection of the 3D blur-model jump versus 1D sweep, structure-tensor sharpness map with colorbar, sharp focus output, and budget switches at 20 and 38 frames to the trained jump network).

> Quadratic line search, following Zhang and colleagues, twenty twenty-six, sweeps one axis at a time. This training-free controller runs three physical stages on one CPU thread. Polar Fourier ratios cancel texture and isolate blur and elongation. One clear probe or three blurred probes fit a three-dimensional jump. Sharpness polish checks six neighbors and stops on the sharpest frame. From twenty frames up, the combined controller adds a jump network.

## Segment 3 (0:50-1:20): Real micrographs and headline gains by budget
Visual cue: Figure 2 (median-gain Volume 31 side-by-side: quadratic line search wrong stop at 8 frames versus the training-free controller reaching exact optimum at 21 frames), transitioning to Figure 3 (grouped bars across 50, 25, and 15 frames and paired bootstrap forest plot).

> On Volume thirty-one micrographs, quadratic line search stalls while the training-free controller hits focus in twenty-one frames. Across ten thousand two hundred six development starts on fourteen volumes, it reaches ninety-two point six percent at twenty-five frames. Line search gets nine percent. At fifty frames it hits ninety-four point five percent. The combined controller reaches ninety-seven point one, and ninety-eight point three across forty.

## Segment 4 (1:20-1:42): Equal-footing polish control and assumed shot noise
Visual cue: Figure 3b (paired bootstrap gains for the training-free controller versus the SEM-FASTGym reinforcement-learning baseline with identical local sharpness polish at 50, 25, and 15 frames) transitioning to the shot-noise panel from the 26-volume training stress study.

> This polish lifts the SEM-FASTGym reinforcement-learning baseline to eighty-six point nine percent at fifty frames. The training-free controller leads by seven point six points, and thirty-four at fifteen. Under assumed shot noise on twenty-six training volumes, it scores ninety-one point two versus seventy-one point six percent.

## Segment 5 (1:42-2:00): Offline verification
Visual cue: Final 20 seconds (0:55-1:15) of the working demo capture clip showing standard-library SHA-256 offline replay checks passing in seconds, followed by the repository link card (https://github.com/iamkucuk/mic3-fast-sem-autofocus).

> In the simulator, two hundred sixteen live episodes for each controller match offline logs with zero mismatches. Eleven standard-library Python scripts verify hashes and recompute tables offline in seconds. Code and logs are in the repository.
