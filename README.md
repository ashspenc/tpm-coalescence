# tpm-coalescence

**Can measured droplet size distributions from a cloud chamber tell us how strong
collision–coalescence is, and under what chamber conditions does it become detectable?**

## Background

The steady FP-Smol model describes the droplet size distribution in a turbulent
cloud chamber: droplets are injected at the smallest size, grow by condensation,
spread in size by turbulent fluctuations, and fall out by settling. This project
adds **collision–coalescence** (droplets colliding and merging) to that model and
asks whether its effect can be seen in, and measured from, chamber data.

## The three questions

1. **How big is the effect?**
   Solve the steady model with and without coalescence and compare the size
   distributions. How many droplets does coalescence remove, and how does that
   depend on the chamber conditions?

2. **Can the data measure it?**
   Use Relevon (Fisher information and MBAM model reduction) to find whether the
   strength of coalescence can be pinned down from measured counts, or whether it
   trades off against other parameters.

3. **How would you design an experiment to measure it?**
   Find which chamber conditions (for example, several injection rates) make the
   coalescence strength measurable.
