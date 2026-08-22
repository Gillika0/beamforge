# BeamForge - Theoretical Foundation

## Table of Contents

1. [Array Factor Theory](#1-array-factor-theory)
2. [Steering Vector Derivation](#2-steering-vector-derivation)
3. [Windowing Functions](#3-windowing-functions)
4. [Dolph-Chebyshev Method](#4-dolph-chebyshev-method)
5. [Link Budget Analysis](#5-link-budget-analysis)
6. [Orbital Mechanics](#6-orbital-mechanics)
7. [Routing Algorithms](#7-routing-algorithms)

---

## 1. Array Factor Theory

### Uniform Linear Array (ULA)

For an N-element ULA along the **x-axis** with element spacing $d$ (in wavelengths $\lambda$), the array factor is:

$$AF(\theta) = \sum_{n=0}^{N-1} w_n \cdot e^{j \cdot k \cdot n \cdot d \cdot \sin\theta}$$

where:
- $k = \frac{2\pi}{\lambda}$ is the wavenumber
- $w_n$ is the complex weight for element $n$
- $\theta$ is the angle from broadside ($\theta=0^\circ$ is broadside, $\theta=90^\circ$ is endfire)

**Normalized array factor:**

$$\hat{AF}(\theta) = \frac{AF(\theta)}{AF(\theta_0)}$$

where $\theta_0$ is the steering direction.

### Uniform Planar Array (UPA)

For an $N_x \times N_y$ UPA in the x-y plane:

$$AF(\theta, \phi) = \sum_{m=0}^{N_x-1} \sum_{n=0}^{N_y-1} w_{m,n} \cdot e^{j \cdot k \cdot (m \cdot d_x \cdot \sin\theta \cdot \cos\phi + n \cdot d_y \cdot \sin\theta \cdot \sin\phi)}$$

### Half-Power Beamwidth (HPBW)

The HPBW is the angular width where the power drops to half (-3 dB) of the peak:

$$\text{HPBW} \approx \frac{0.886 \cdot \lambda}{N \cdot d} \text{ (radians)}$$

For a ULA with uniform weighting and $d = \lambda/2$:

$$\text{HPBW} \approx \frac{1.78}{N} \text{ (radians)}$$

### Grating Lobes

Grating lobes appear when element spacing exceeds $\lambda/2$. For a broadside-steered array along the x-axis, grating lobes satisfy:

$$d > \frac{\lambda}{2} \implies \sin\theta_g = \sin\theta_0 \pm \frac{m\lambda}{d}$$

where $m$ is an integer.

### Directivity

For a broadside ULA with uniform weights:

$$D = N \quad \text{(linear)}$$

$$D_{\text{dBi}} = 10 \log_{10}(N)$$

---

## 2. Steering Vector Derivation

The steering vector $\mathbf{a}(\theta_0, \phi_0)$ represents the phase progression across array elements for a signal arriving from direction $(\theta_0, \phi_0)$:

$$\mathbf{a}(\theta_0, \phi_0) = \begin{bmatrix} 1 \\ e^{j \cdot k \cdot \mathbf{r}_1 \cdot \hat{\mathbf{u}}(\theta_0, \phi_0)} \\ e^{j \cdot k \cdot \mathbf{r}_2 \cdot \hat{\mathbf{u}}(\theta_0, \phi_0)} \\ \vdots \\ e^{j \cdot k \cdot \mathbf{r}_{N-1} \cdot \hat{\mathbf{u}}(\theta_0, \phi_0)} \end{bmatrix}$$

where:
- $\mathbf{r}_n$ is the position vector of element $n$
- $\hat{\mathbf{u}}(\theta, \phi) = [\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta]^T$ is the unit direction vector

**For ULA along x-axis (with $p_n = n \cdot d$ in wavelengths):**

$$\mathbf{a}(\theta) = \begin{bmatrix} 1 \\ e^{j \cdot k \cdot d \cdot \sin\theta} \\ e^{j \cdot 2k \cdot d \cdot \sin\theta} \\ \vdots \\ e^{j \cdot (N-1)k \cdot d \cdot \sin\theta} \end{bmatrix}$$

---

## 3. Windowing Functions

Windowing functions apply amplitude tapering to reduce side lobes at the cost of beamwidth.

### Rectangular Window

$$w(n) = 1, \quad 0 \leq n < N$$

- Peak SLL: -13.26 dB
- Narrowest beamwidth

### Hamming Window

$$w(n) = 0.54 - 0.46 \cos\left(\frac{2\pi n}{N-1}\right)$$

- Peak SLL: -42.5 dB
- Beamwidth: 1.5× rectangular

### Hanning Window

$$w(n) = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)$$

- Peak SLL: -31.5 dB
- Beamwidth: 1.5× rectangular

### Blackman Window

$$w(n) = 0.42 - 0.5 \cos\left(\frac{2\pi n}{N-1}\right) + 0.08 \cos\left(\frac{4\pi n}{N-1}\right)$$

- Peak SLL: -58.1 dB
- Beamwidth: 1.7× rectangular

---

## 4. Dolph-Chebyshev Method

The Dolph-Chebyshev window provides the narrowest beamwidth for a given side lobe level.

### Chebyshev Polynomial

The Chebyshev polynomial of degree $N-1$ is:

$$T_{N-1}(x) = \cos\left((N-1) \arccos(x)\right), \quad |x| \leq 1$$

### Design Method

1. Choose desired SLL ratio: $R = 10^{SLL_{\text{dB}}/20}$
2. Compute parameter: $x_0 = \cosh\left(\frac{1}{N-1} \cosh^{-1}(R)\right)$
3. Window coefficients via inverse DFT of Chebyshev polynomial samples

**Properties:**
- Equal-level side lobes
- Minimum beamwidth for specified SLL
- Trade-off: Higher SLL suppression → wider beamwidth

---

## 5. Link Budget Analysis

### Friis Transmission Equation

$$P_r = P_t + G_t + G_r - L_{tx} - L_{rx} - \text{FSPL}$$

where:
- $P_r$: Received power (dBm)
- $P_t$: Transmit power (dBm)
- $G_t, G_r$: Antenna gains (dBi)
- $L_{tx}, L_{rx}: Line losses (dB)

### Free Space Path Loss (FSPL)

$$\text{FSPL} = 20 \log_{10}\left(\frac{4\pi d f}{c}\right)$$

where:
- $d$: Distance (m)
- $f$: Frequency (Hz)
- $c$: Speed of light (m/s)

### Link Margin

$$\text{Margin} = P_r - P_{\text{threshold}}$$

- Margin > 0: Link viable
- Margin < 0: Link broken

### EIRP

$$\text{EIRP} = P_t + G_t - L_{tx}$$

---

## 6. Orbital Mechanics

### Keplerian Orbital Elements

| Symbol | Name | Description |
|--------|------|-------------|
| $a$ | Semi-major axis | Size of orbit |
| $e$ | Eccentricity | Shape of orbit (0 = circular) |
| $i$ | Inclination | Tilt of orbital plane |
| $\Omega$ | RAAN | Orientation of ascending node |
| $\omega$ | Argument of perigee | Orientation of perigee |
| $\nu$ | True anomaly | Position in orbit |

### Mean Motion

$$n = \sqrt{\frac{\mu}{a^3}}$$

where $\mu = 398600.4418 \text{ km}^3/\text{s}^2$ (Earth's gravitational parameter).

### Orbital Period

$$T = 2\pi\sqrt{\frac{a^3}{\mu}}$$

### Position in Orbital Plane

For circular orbit ($e = 0$):

$$\mathbf{r}_{\text{orb}} = \begin{bmatrix} a \cos\nu \\ a \sin\nu \\ 0 \end{bmatrix}$$

### ECI Transformation

$$\mathbf{r}_{\text{ECI}} = \mathbf{R}_3(-\Omega) \cdot \mathbf{R}_1(-i) \cdot \mathbf{R}_3(-\omega) \cdot \mathbf{r}_{\text{orb}}$$

### Walker Delta Constellation

Specification: $T/P/F$ where:
- $T = P \times S$: Total satellites
- $P$: Number of orbital planes
- $F$: Phasing parameter

**RAAN spacing:** $\Delta\Omega = \frac{360°}{P}$

**True anomaly spacing:** $\Delta\nu = \frac{360°}{S}$

**Inter-plane phase offset:** $\delta\nu = F \cdot \frac{\Delta\nu}{P}$

---

## 7. Routing Algorithms

### Dijkstra's Algorithm

**Objective:** Minimize hop count

**Complexity:** $O((V + E) \log V)$ with binary heap

**Pseudocode:**
```
Dijkstra(G, source, target):
    dist[source] = 0
    for each vertex v ≠ source:
        dist[v] = ∞
    priority_queue ← {(0, source)}
    
    while priority_queue ≠ ∅:
        (d, u) ← extract_min(priority_queue)
        if u = target: return path
        if d > dist[u]: continue
        for each neighbor v of u:
            if dist[u] + weight(u,v) < dist[v]:
                dist[v] = dist[u] + weight(u,v)
                pred[v] = u
                insert(priority_queue, (dist[v], v))
    
    return NO_PATH
```

### A* Algorithm

**Objective:** Minimize latency = distance/c + processing_delay

**Heuristic:** $h(n) = \frac{\|\mathbf{r}_n - \mathbf{r}_{\text{target}}\|}{c}$

**Admissibility:** $h(n) \leq h^*(n)$ (never overestimates)

**Complexity:** $O((V + E) \log V)$

**Pseudocode:**
```
A*(G, source, target):
    g[source] = 0
    f[source] = h(source)
    open_set ← {source}
    
    while open_set ≠ ∅:
        u ← argmin f(v) for v ∈ open_set
        if u = target: return path
        open_set ← open_set \ {u}
        for each neighbor v of u:
            tentative_g = g[u] + cost(u,v)
            if tentative_g < g[v]:
                g[v] = tentative_g
                f[v] = g[v] + h(v)
                pred[v] = u
                if v ∉ open_set: open_set ← open_set ∪ {v}
    
    return NO_PATH
```

### Handover with Hysteresis

To prevent ping-pong handovers:

$$\text{Handover if: } \text{Elev}_{\text{new}} > \text{Elev}_{\text{current}} + \Delta_{\text{hysteresis}}$$

Typical $\Delta_{\text{hysteresis}} = 3 \text{ dB}$

---

## References

1. Balanis, C. A. (2016). *Antenna Theory: Analysis and Design*. Wiley.
2. Mailloux, R. J. (2018). *Phased Array Antenna Handbook*. Artech House.
3. Vallado, D. A. (2013). *Fundamentals of Astrodynamics and Applications*. Microcosm Press.
4. Bertsekas, D. P. (2015). *Network Optimization: Continuous and Discrete Models*. Athena Scientific.
