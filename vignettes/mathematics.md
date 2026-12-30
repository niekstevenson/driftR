## The likelihood of a time and a choice

If a participant responds at time $r$ and chooses the upper boundary,
`ddm_likelihood()` returns the joint density of that time and choice.
Integrating this density over all times gives the probability of choosing
the upper boundary. Summing both choice densities gives the density of the
response time alone.

In [Ratcliff's diffusion model (1978)](https://doi.org/10.1037/0033-295X.85.2.59),
evidence starts at $aZ$ between boundaries $0$ and $a$. With unit diffusion
standard deviation, the evidence at decision time $u$ is

$$
X(u)=aZ+Vu+W(u),
$$

where $W$ is standard Brownian motion. The first boundary reached determines
the choice. The response time is the first hitting time plus a non-decision
time $N$. Following [Ratcliff and Tuerlinckx (2002)](https://doi.org/10.3758/BF03196302),
the model allows three independent sources of variation across trials.

| Trial quantity | Distribution | rogR arguments |
|---|---|---|
| Drift $V$ | Normal with mean $v$ and SD $s_v$ | `v`, `sv` |
| Relative start $Z$ | Uniform on $[z-s_z/2,z+s_z/2]$ | `z`, `sz` |
| Non-decision time $N$ | Uniform on $[t_0,t_0+s_{t_0}]$ | `t0`, `st0` |

A zero SD or width fixes the corresponding quantity. In rogR, `t0` is
the minimum non-decision time. This convention matters when differentiating
with respect to `st0`.

### One calculation for both choices

Brownian scaling lets us divide distances by $a$ and times by $a^2$.
Reflect the process for an upper response so that the chosen boundary
is always at zero. Let $w$ be the mean distance to that boundary, $b$ the
mean drift away from it and $\epsilon$ the sign of the reflection.

| Choice | $\epsilon$ | $w$ | $b$ |
|---|---:|---:|---:|
| Lower | $1$ | $z$ | $av$ |
| Upper | $-1$ | $1-z$ | $-av$ |

The remaining scaled quantities are

$$
t=\frac{r-t_0}{a^2},\qquad h=\frac{s_{t_0}}{a^2},\qquad
s=a s_v,\qquad q=s_z.
$$

Write $f(\tau,x)$ for the decision density at a given start $x$,
averaged over drift. Set $l=w-q/2$ and $u=w+q/2$. Averaging over the
starting point and then the extra non-decision delay gives

$$
\bar f(\tau)=\frac{1}{q}\int_l^u f(\tau,x)\,dx,\qquad
g(t,h)=\frac{1}{h}\int_{t-h}^t \bar f(\tau)\,d\tau.
$$

The trial density in seconds is $g(t,h)/a^2$. Densities are zero at
nonpositive decision times. For $q=0$ use $f(\tau,w)$, and for $h=0$
use $\bar f(t)$.

These two averages explain the main computational choice in rogR.
With fixed drift, each term of the long-time series separates into a
function of $x$ and a function of $\tau$. Both averages can then be
taken analytically. With variable drift, the two arguments interact.
At short times we can still integrate over $x$ by completing a square.

## Decision time and drift

For a fixed relative start $x$ and zero drift, two classical expressions
give the same first-passage density. The first sums reflected copies of
the starting point, called images. The second sums sine waves.
[Navarro and Fuss (2009)](https://doi.org/10.1016/j.jmp.2009.02.003)
show how choosing between the series reduces the number of terms needed.

$$
\begin{aligned}
f_0(t,x)
&=\frac{1}{\sqrt{2\pi t^3}}\sum_{k\in\mathbb Z}
(x+2k)\exp\left[-\frac{(x+2k)^2}{2t}\right]\\
&=\pi\sum_{k=1}^{\infty} k\sin(k\pi x)
\exp\left[-\frac{k^2\pi^2 t}{2}\right].
\end{aligned}
$$

For drift $\beta$, multiply either series by $\exp(-\beta x-\beta^2t/2)$.
Averaging this factor over $\beta\sim\mathcal N(b,s^2)$ gives the
drift integral of [Tuerlinckx (2004)](https://doi.org/10.3758/BF03206552).
Completing the square with $D=1+s^2t$ gives

$$
f(t,x)=\frac{f_0(t,x)}{\sqrt D}
\exp\left(\frac{s^2x^2-2bx-b^2t}{2D}\right).
$$

[Hartmann and Klauer (2021)](https://doi.org/10.1016/j.jmp.2021.102550)
derive partial derivatives of the first-passage density and cumulative
probability. To see which quantities the density and its derivatives
share, write $Q=(x+bt)/D$ and $H=(b-s^2x)/D$. Differentiating the factor
above gives

$$
\begin{aligned}
f_b&=-Q f, & f_s&=s(Q^2-t/D)f,\\
f_x&=G(f_{0,x}-Hf_0), &
f_t&=G\left[f_{0,t}-\tfrac12(H^2+s^2/D)f_0\right],
\end{aligned}
$$

where $G=f/f_0$ and subscripts denote partial derivatives. The drift
derivatives need only the density. For $f_{0,x}$ and $f_{0,t}$, rogR
differentiates each image or sine term as it adds it to the sum.

## Averaging over starting points

For any positive width $q$, differentiating the limits gives

$$
\bar f_w(t)=\frac{f(t,u)-f(t,l)}{q},\qquad
\bar f_q(t)=\frac{\{f(t,u)+f(t,l)\}/2-\bar f(t)}{q}.
$$

Moving the centre shifts both endpoints in the same direction. Increasing
the width moves them apart and also changes the normalizing factor $1/q$.
These identities apply to cumulative probabilities as well.

### Short times

[Fernandez (2026)](https://doi.org/10.2139/ssrn.7507587) shows that the
starting-point integral of each drift-averaged image is a truncated
Gaussian moment. In the coordinates used by rogR, put $c=2k$, $y=x+c$,
$\mu=-t(b+s^2c)$ and $\sigma^2=tD$. Completing the square gives

$$
-\frac{y^2}{2t}+\frac{s^2x^2-2bx-b^2t}{2D}
=bc+\frac{s^2c^2}{2}-\frac{(y-\mu)^2}{2\sigma^2}.
$$

Let $\phi_{\mu,\sigma}$ be the normal density with that mean and SD.
Define the unnormalized moments and the factor outside the integral by

$$
M_j=\int_{l+c}^{u+c} y^j\phi_{\mu,\sigma}(y)\,dy,\qquad
K_c=\frac{\exp(bc+s^2c^2/2)}{tq}.
$$

The image contributes $K_c M_1$ to $\bar f(t)$. This formula also covers
fixed drift by setting $s=0$. To differentiate it with respect to drift,
substitute $Q=(y+bt-c)/D$ in $f_b=-Q f$.
Writing $d=bt-c$, the drift derivatives of this image are

$$
\begin{aligned}
\partial_b(K_c M_1)&=-\frac{K_c}{D}(M_2+d M_1),\\
\partial_s(K_c M_1)&=\frac{s K_c}{D}
\left[\frac{M_3+2d M_2+d^2 M_1}{D}-t M_1\right].
\end{aligned}
$$

The time derivative also needs at most $M_3$. For one image,
$f_{0,t}$ multiplies the zero-drift term by $(y^2/t^2-3/t)/2$, and
$H^2$ is quadratic in $y$. This is the moment method of
[Fernandez, Appendix D](https://github.com/kiante-fernandez/ddm-starting-point-closed-form/blob/master/verify/symbolic_proof.py#L111-L120).
Integration by parts gives the recurrence

$$
M_j=\mu M_{j-1}+(j-1)\sigma^2 M_{j-2}
-\sigma^2\left[y^{j-1}\phi_{\mu,\sigma}(y)\right]_{l+c}^{u+c}.
$$

Start with the normal probability $M_0$ and omit the middle term for
$j=1$. In rogR, the factor $\exp(bc+s^2c^2/2)$ is absorbed into the
normal tails before subtraction. This avoids multiplying a huge number
by a probability that has already rounded to zero. For very narrow
starting ranges, rogR can integrate the density directly to avoid
subtracting almost equal endpoint values.

### Long times with variable drift

Fernandez also derives an integral in terms of the complex error
function. Here rogR uses Gauss–Legendre quadrature over $x$. At a given
time, every starting point uses the same weights
$k\exp(-k^2\pi^2t/2)$. rogR computes them once and obtains successive
sines by the recurrence

$$
\sin((k+1)\theta)=2\cos(\theta)\sin(k\theta)-\sin((k-1)\theta),
\qquad \theta=\pi x.
$$

At a quadrature node $\xi$ on $[-1,1]$, the start is $x=w+q\xi/2$.
The same evaluation supplies $f_x$ for the centre derivative and
$(\xi/2)f_x$ for the width derivative. This form stays well conditioned
as $q$ approaches zero.

## Averaging over non-decision time

Let $C(t)$ be the cumulative probability of this choice by decision time
$t$, with $C(t)=0$ for $t\leq 0$. For $h>0$ the fundamental theorem of
calculus gives two forms of the same average,

$$
g(t,h)=\frac{C(t)-C(t-h)}{h}=\int_0^1\bar f(t-hy)\,dy.
$$

If $t<h$, only part of the non-decision range can produce the observed
response. The denominator is still the full width $h$. For fixed drift,
rogR can evaluate both averages analytically, using a different form at
each end of the time range.

### Fixed drift at long times

[Tuerlinckx (2004)](https://doi.org/10.3758/BF03206552) integrates over
uniform starting points and non-decision times at fixed drift. The
separation is easiest to see for one sine term. Write $p=k\pi$ and
$\lambda=(p^2+b^2)/2$. The term factors as
$p\,e^{-bx}\sin(px)e^{-\lambda\tau}$.

For $t>h$ its contribution to $g$ is $p S B$, where

$$
\begin{aligned}
S&=\frac{1}{q}
\left[-\frac{e^{-bx}\{b\sin(px)+p\cos(px)\}}{b^2+p^2}\right]_l^u,\\
B&=e^{-\lambda(t-h)}\frac{1-e^{-\lambda h}}{\lambda h}.
\end{aligned}
$$

The zero-width limits are $S=e^{-bw}\sin(pw)$ and $B=e^{-\lambda t}$.
For rogR we differentiate these two factors separately so the gradient
can reuse the terms in the density. With $J(x)=e^{-bx}\sin(px)$,

$$
\begin{aligned}
S_w&=\frac{J(u)-J(l)}{q},&
S_q&=\frac{\{J(u)+J(l)\}/2-S}{q},\\
B_t&=-\lambda B,&
B_h&=B\left(\frac{\lambda}{1-e^{-\lambda h}}-\frac1h\right).
\end{aligned}
$$

Drift enters both factors. The derivative of the term with respect to
$b$ is $p(S_b B+b S B_\lambda)$. Differentiating the expressions above gives

$$
\begin{aligned}
S_b&=\frac{[e^{-bx}\{x(b\sin(px)+p\cos(px))-\sin(px)\}]_l^u/q-2bS}
{b^2+p^2},\\
\frac{B_\lambda}{B}&=-t+\frac{h}{1-e^{-\lambda h}}-\frac{1}{\lambda}.
\end{aligned}
$$

rogR evaluates $1-e^{-\lambda h}$ with `-expm1(-lambda * h)`. For
small $\lambda h$ it uses $B_h/B\approx\lambda/2+\lambda^2h/12$ to
avoid cancellation. All these terms use the same endpoint sines,
cosines and exponentials.

### Fixed drift at short times

For short times, the cumulative image series of
[Blurton, Kesselmeier and Gondan (2012)](https://doi.org/10.1016/j.jmp.2012.09.002)
converges faster. We derive the starting-point average used in rogR
directly from its two normal tails. As above, $c=2k$ and $y=x+c$.
Put $\delta=\operatorname{sign}(y)$, which is constant on $[l,u]$.
With $\Phi$ and $\phi$ the standard normal CDF and density, write

$$
\begin{aligned}
A(x)&=e^{bc}\Phi\left(-\delta\frac{y+bt}{\sqrt t}\right),\\
B(x)&=e^{-b(2x+c)}\Phi\left(-\delta\frac{y-bt}{\sqrt t}\right).
\end{aligned}
$$

The image contributes $\delta(A+B)$ at start $x$. The key simplification
comes from expanding the exponents,

$$
e^{bc}\phi\left(\frac{y+bt}{\sqrt t}\right)
=e^{-b(2x+c)}\phi\left(\frac{y-bt}{\sqrt t}\right).
$$

Thus $B_x=A_x-2bB$. With $I_A=\int_l^u A(x)\,dx$ and likewise for $I_B$,
integration by parts gives

$$
\begin{aligned}
I_A&=\left[(y+bt)A(x)-\delta\sqrt t\,e^{bc}
       \phi\left(\frac{y+bt}{\sqrt t}\right)\right]_l^u,\\
I_B&=\frac{[A(x)-B(x)]_l^u}{2b}\qquad (b\ne 0).
\end{aligned}
$$

Summing $\delta(I_A+I_B)/q$ gives $C(t)$. The same cancellation gives
$A_b+B_b=cA-(2x+c)B$. For the drift derivative we therefore need just
one more integral, obtained by multiplying $B_x=A_x-2bB$ by $x$,

$$
\int_l^u xB(x)\,dx
=\frac{[x\{A(x)-B(x)\}]_l^u-I_A+I_B}{2b}.
$$

At $b=0$, $A=B$ and the drift derivative of $A+B$ reduces to $-2xA$.
The corresponding primitive follows from one more integration by parts,

$$
\int xA(x)\,dx =
\left(\frac{y^2-t}{2}-cy\right)A(x)
-\delta\sqrt t\left(\frac y2-c\right)\phi(y/\sqrt t).
$$

This gives the derivative at zero drift without division by $b$. For very
small nonzero drift the endpoint differences can lose precision, so rogR
can use quadrature instead.

### Cumulative probability with variable drift

With normally distributed drift and a fixed start, rogR uses the result of
[Blurton, Kesselmeier and Gondan (2017)](https://doi.org/10.1016/j.jmp.2016.11.003).
In the notation above, averaging each tail over $\beta\sim\mathcal N(b,s^2)$
amounts to the identity

$$
\mathbb E\left[e^{j\beta}\Phi\left(-\delta\frac{y\pm\beta t}{\sqrt t}\right)\right]
=e^{jb+j^2s^2/2}
\Phi\left(-\delta\frac{y\pm(b+js^2)t}{\sqrt{tD}}\right).
$$

Use $j=c$ with the plus sign for $A$, and $j=-2x-c$ with the minus
sign for $B$. Completing the square shifts the drift mean by $js^2$.
Averaging the normal CDF over that shifted drift gives the denominator
$\sqrt{tD}$. If the start also varies, rogR can average these tails over $x$.

### Choosing how to differentiate the time average

Increasing `t0` moves both endpoints to earlier decision times.
Increasing `st0` moves only the lower endpoint and increases the averaging
width. Direct differentiation gives

$$
g_t=\frac{\bar f(t)-\bar f(t-h)}{h},\qquad
g_h=\frac{\bar f(t-h)-g(t,h)}{h}.
$$

When $h$ is small, each numerator subtracts nearly equal values.
Differentiating the integral over $y$ instead gives

$$
g_t=\int_0^1 \bar f'(t-hy)\,dy,\qquad
g_h=-\int_0^1 y\bar f'(t-hy)\,dy.
$$

[Fernandez (2026)](https://doi.org/10.2139/ssrn.7507587) also evaluates
the likelihood and its gradient on shared time nodes. In rogR the
numerical integral is split into intervals and evaluated in
$\sqrt{\tau}$ to resolve the steep leading edge of the density.
The two derivative formulas let rogR use the same nodes on narrow
intervals and switch to endpoints on wide intervals where positive
and negative values of $\bar f'$ can nearly cancel.

At $h=0$ the limits are $g=\bar f(t)$ and $g_h=-g_t/2$. Consequently
the right derivative with respect to `st0` is half the derivative with
respect to `t0`. The right derivatives at `sv = 0` and `sz = 0` vanish
because both distributions spread symmetrically about their means.

### Returning to the model parameters

For a recorded time and choice with positive density, the log likelihood
is $\ell=\log g-2\log a$. Boundary separation changes both the drift and
time scales. Applying the chain rule gives

$$
\ell_a=\frac{1}{a}\left[
\frac{b g_b+s g_s-2t g_t-2h g_h}{g}-2\right].
$$

The last term comes from converting the time density back to seconds.
The other six entries of `ddm_gradient()` are

$$
\begin{aligned}
\ell_v &= \epsilon a\,g_b/g, & \ell_{s_v} &= a\,g_s/g,\\
\ell_z &= \epsilon\,g_w/g, & \ell_{s_z} &= g_q/g,\\
\ell_{t_0} &= -g_t/(a^2 g), & \ell_{s_{t_0}} &= g_h/(a^2 g).
\end{aligned}
$$

The headers are in `system.file("include", "rogR", package = "rogR")`.
In `wiener.h` and `ddm.h`, the field `Score.t` stores the derivative
with respect to a shift of the time origin, hence $-g_t$. To keep small
densities representable, rogR factors a common exponential out of the
density and its derivatives. This factor cancels in their ratios.

## Missing choices, censoring and truncation

For a recorded time with an unknown choice, add the two joint densities.
For a censored time, integrate the density of each possible choice over
the allowed time range. Both operations use the same rule for combining
positive contributions $p_1$ and $p_2$,

$$
\nabla\log(p_1+p_2)
=\frac{p_1\nabla\log p_1+p_2\nabla\log p_2}{p_1+p_2}.
$$

### The probability of a time interval

Consider one choice and a response window $[L,U]$ in seconds. Write
$L'=(L-t_0)/a^2$ and $U'=(U-t_0)/a^2$. Given decision time $\tau$, the
extra delay must fall in both $[0,h]$ and $[L'-\tau,U'-\tau]$.
For $h>0$, conditioning on $\tau$ gives the probability

$$
P=\int_0^\infty \bar f(\tau)\,\omega(\tau)\,d\tau,\qquad
\omega(\tau)=\frac{\max\{0,\min(h,U'-\tau)-\max(0,L'-\tau)\}}{h}.
$$

For example, with a deadline of 800 ms and non-decision time uniform
from 200 to 300 ms, a decision taking 550 ms leads to a timeout on half
the trials. This is the overlap of two intervals under a uniform
distribution. It also gives a way to evaluate a small tail probability
directly, without subtracting two cumulative probabilities close to one.

### Differentiating the overlap

In rogR the time derivatives come from moving the edges of the overlap.
We derive them here by writing $F_h(x)=\min(1,\max(0,x/h))$ for the CDF
of the delay.
Then $\omega(\tau)=F_h(U'-\tau)-F_h(L'-\tau)$. Let $I_E(\tau)$ equal
one when $E-h<\tau<E$ and zero otherwise. Away from the corners,

$$
\begin{aligned}
\omega_{L'}&=-I_{L'}/h, & \omega_{U'}&=I_{U'}/h,\\
\omega_h&=\frac{(L'-\tau)I_{L'}-(U'-\tau)I_{U'}}{h^2}.
\end{aligned}
$$

The weight is continuous where its slope changes, so boundary terms
from adjacent pieces cancel. Integrating each derivative against
$\bar f$ gives $P_{L'}$, $P_{U'}$ and $P_h$ using the same density
values as $P$. For an infinite upper limit the upper edge contributes
zero. For $h=0$ the interval probability is $C(U')-C(L')$ and the
endpoint derivatives are $-\bar f(L')$ and $\bar f(U')$.

The chain rule for a probability differs from that for a time density.
There is no density conversion factor, and both time limits depend on
$a$ and $t_0$. For $\ell=\log P$ the affected derivatives are

$$
\begin{aligned}
\ell_a&=\frac{bP_b+sP_s-2(L'P_{L'}+U'P_{U'}+hP_h)}{aP},\\
\ell_{t_0}&=-\frac{P_{L'}+P_{U'}}{a^2P},\qquad
\ell_{s_{t_0}}=\frac{P_h}{a^2P}.
\end{aligned}
$$

The other derivatives follow by replacing $g$ by $P$ in the density
formulas. At $h=0$ the same half-derivative rule for `st0` applies.

In `interval.h`, rogR integrates the sloping parts of the overlap
numerically and reuses the time average for the flat part. When drift is
fixed and the whole interval lies in the long-time range, there is a
shorter calculation. Integrating the sine term $p S B$ from $L'$ to $U'$
multiplies its value at $L'$ by

$$
\frac{1-e^{-\lambda(U'-L')}}{\lambda}.
$$

The factor becomes $1/\lambda$ for an infinite upper limit. Thus the
same sine terms supply a density, a finite interval or a right tail.

### Conditioning on which trials were retained

Truncation divides the contribution for the recorded event by the
probability of a response between `LT` and `UT`, summed over both
choices. For example, a timeout above `UC` with unknown choice contributes

$$
\log\Pr(\text{UC}<R\leq\text{UT})
-\log\Pr(\text{LT}\leq R\leq\text{UT}),
$$

where $R$ is response time. Subtract the corresponding gradients as
well. If the choice is known, restrict only the numerator to that choice.

## Simulation

[Drugowitsch (2016)](https://doi.org/10.1038/srep20490) uses bounds from
alternating first-passage series to decide whether to accept a proposed
time. His construction handles unequal distances by simulating successive
exits from symmetric intervals. The proposal we derive for rogR draws
a boundary and time together using the two actual distances.

### A proposal from one-boundary hitting times

Fix the trial's drift $V$ and start $Z$. On the unit scale the lower
boundary has distance $d=Z$ and drift towards it $m=-aV$. For the upper
boundary, $d=1-Z$ and $m=aV$. With the other boundary absent, the
standard Brownian first-passage density and its total mass are

$$
j_d(t)=\frac{d}{\sqrt{2\pi t^3}}
\exp\left[-\frac{(d-mt)^2}{2t}\right],
\qquad P_d=\min\{1,e^{2md}\}.
$$

For zero drift, the reflection principle gives the probability of a hit
by time $t$ as $2\Phi(-d/\sqrt t)$. Differentiating gives $j_d$ at
$m=0$. The same drift factor as in the two-boundary formula gives the
general case. To see why the mass can be below one, compare $m$ and $-m$.
Their densities differ by the constant factor $e^{2md}$, and the
boundary in the direction of drift is eventually reached with probability
one. Given a hit, either sign of nonzero drift gives an inverse Gaussian
with mean $d/|m|$ and shape $d^2$. rogR draws it using the method of
[Michael, Schucany and Haas (1976)](https://doi.org/10.1080/00031305.1976.10479147).
At zero drift the time is $d^2/G^2$ with $G$ standard normal.

Choose a boundary with probability $P_d/S$, where
$S=P_{\mathrm{lower}}+P_{\mathrm{upper}}$, then draw a time from
$j_d/P_d$. The joint proposal density is therefore $j_d(t)/S$.

### Accounting for the other boundary

Let $p_d(t)$ be the density of reaching this boundary at $t$ before
the other one. These paths are a subset of the paths counted in
$j_d(t)$, so $p_d(t)/j_d(t)$ is a valid acceptance probability. Both
densities contain the same drift factor $\exp(md-m^2t/2)$. It cancels,
leaving

$$
\frac{p_d(t)}{j_d(t)}
=\frac{f_0(t,d)}{d\exp(-d^2/(2t))/\sqrt{2\pi t^3}}.
$$

In `simulate.h`, the short-time calculation starts with the image at
$d$, then alternately subtracts and adds images at distances
$2-d,2+d,4-d,4+d,\ldots$. For $t<1$ their magnitudes decrease because
$x\exp(-x^2/(2t))$ decreases for $x\geq 1$. Successive partial sums bound
the ratio. As soon as both bounds lie on the same side of one uniform
draw, the decision is settled.

For $t\geq 1$, rogR can often reject the proposal before evaluating
the sine series. To derive the bound in `simulate.h`, use
$|\sin(k\pi d)|\leq k\pi d$ and $d\leq 1$ in the ratio above. Then

$$
t^3\frac{p_d(t)}{j_d(t)}
\leq \pi^2\sqrt{2\pi}\,t^{9/2}e^{1/(2t)}
\sum_{k=1}^\infty k^2 e^{-k^2\pi^2t/2}.
$$

Each term on the right decreases for $t\geq 1$, since
$9/(2t)-1/(2t^2)-k^2\pi^2/2<0$. At $t=1$ the bound is about $0.29335$.
Thus a uniform draw above $0.30/t^3$ guarantees rejection. Otherwise
rogR evaluates the sine series.

Multiplying the proposal density by the acceptance probability gives
$p_d(t)/S$. Integrating over time and summing over choices gives an
acceptance probability of $1/S$. The expected number of proposals is
therefore $S\leq 2$, even for an off-centre start.

After a rejection, keep $V$ and $Z$ fixed. Redrawing them would favour
trials with higher acceptance probabilities. Finally, multiply the
accepted decision time by $a^2$ and add $N$ to obtain seconds.

The mathematics was derived with the help of ChatGPT 6.3 Astra.
