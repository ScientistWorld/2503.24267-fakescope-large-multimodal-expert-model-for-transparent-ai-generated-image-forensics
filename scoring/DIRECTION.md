# Direction

Stay within transparent AI-generated image forensics: detect generated images, give a fake probability
whose scale holds across generators, and where possible give human-usable evidence for the decision.

The open problem this gym measures is **generalisation to unseen generators**. Detectors trained on
a few generators score well on those generators and much worse on new ones. Promising directions:

- training signals that capture generic traces of synthesis rather than one generator's fingerprint;
- robustness to resizing and recompression, which real-world images undergo;
- scores that rank fakes from every generator above photographs, so that one decision threshold carries over to new generators;
- forensic explanations that point at evidence in the image.

A research contribution should improve detection on images it has not seen. It should not exploit
dataset metadata or look up the source datasets.
