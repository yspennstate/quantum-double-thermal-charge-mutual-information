# Thermal mutual information and the total charge of a disk in a quantum double

Yitzchak Shmalo

For Abelian quantum doubles Iblisdir, Perez-Garcia, Aguado and Pachos showed how the thermal correction to the
area law for mutual information depends on the charge law inside the cut, and they conjectured its form in general:
minus the relative entropy with respect to the squared quantum dimensions. The paper proves this for every finite group
on a family of cuts on the sphere (two square disks joined by a belt of plaquettes), with an error that is uniform in
the temperature, and computes the first correction when the temperature falls as the area grows. For the toric code the entropies at
positive temperature were computed earlier by Castelnovo and Chamon.

- [`main.pdf`](main.pdf), `main.tex`: the paper.
- `code/check_small_sphere.py`: compares the mutual information of the full Gibbs state on small spheres with the
  value given by the exact reduction of the paper (numpy).

Run `python code/check_small_sphere.py`.
