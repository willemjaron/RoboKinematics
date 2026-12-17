# Kinematics Theory

Reference notes for the mathematics implemented in this library. If you have
taken a dynamics course, the machinery here should feel familiar — it is
rigid-body kinematics with a bookkeeping convention bolted on so that a
computer can chain the frames automatically.

**Contents**

1. [Why reference frames](#1-why-reference-frames)
2. [Homogeneous transformations](#2-homogeneous-transformations)
3. [Denavit–Hartenberg parameters](#3-denavithartenberg-parameters)
4. [The DH transformation matrix](#4-the-dh-transformation-matrix)
5. [Worked example: the 2-DOF planar arm](#5-worked-example-the-2-dof-planar-arm)
6. [Forward kinematics](#6-forward-kinematics)
7. [The velocity Jacobian](#7-the-velocity-jacobian)
8. [Computing the Jacobian numerically](#8-computing-the-jacobian-numerically)
9. [Singularities](#9-singularities)
10. [Where this goes next](#10-where-this-goes-next)

---

## 1. Why reference frames

A manipulator is a chain of rigid bodies. Describing the tip's motion directly
in base coordinates gets ugly fast, because every joint's contribution depends
on the configuration of every joint before it. The standard escape is to attach
a coordinate frame to each link and describe only the *relative* motion between
neighbours. Each of those relative descriptions is simple and configuration-
independent in form; the complexity re-emerges only when you compose them,
and composition is something a computer does well.

This is the same idea as the rotating-frame kinematics you would use for a
mechanism in a dynamics course:

```
    v_P = v_O + v_rel + omega x r
```

except that instead of tracking velocity terms by hand at each stage, we
compose *pose* transformations first and differentiate at the very end.

---

## 2. Homogeneous transformations

A rotation `R` and a translation `p` can be packed into a single 4×4 matrix:

```
          +-           -+
          |  R      p   |          R : 3x3 rotation matrix
    T  =  |             |          p : 3x1 translation vector
          |  0 0 0  1   |
          +-           -+
```

Points are carried along as `[x, y, z, 1]^T`. The payoff is that **composition
becomes matrix multiplication**:

```
    T_0^2  =  T_0^1 · T_1^2
```

Two properties worth remembering:

- **Order matters.** `T_0^1 · T_1^2 ≠ T_1^2 · T_0^1`. The product must follow
  the physical order of the links, base outward.
- **The inverse is cheap.** Because `R` is orthonormal,

  ```
      T^-1  =  [ R^T   -R^T p ]
               [  0        1  ]
  ```

  No general 4×4 inversion is needed.

The columns of `R` have a useful reading: column *k* is the frame's *k*-th unit
axis expressed in the parent frame. That is exactly what
`simulation.visualizer.draw_frame` plots as the red/green/blue triads.

---

## 3. Denavit–Hartenberg parameters

There are infinitely many ways to attach a frame to each link. DH is a
convention that pins down the choice, and in doing so reduces the six numbers
of a general rigid-body transformation to **four**.

The trick is to place the axes so that two of the six are forced to zero:

- `z_i` lies along **joint axis _i+1_**,
- `x_i` lies along the **common normal** between `z_{i-1}` and `z_i`.

With the frames placed that way, the transformation from frame `{i-1}` to
frame `{i}` needs only:

| Parameter | Name        | Meaning                                                        |
| :-------: | ----------- | -------------------------------------------------------------- |
|   `a`     | link length | distance from `z_{i-1}` to `z_i`, measured along `x_i`          |
| `alpha`   | link twist  | angle from `z_{i-1}` to `z_i`, measured about `x_i`             |
|   `d`     | link offset | distance from `x_{i-1}` to `x_i`, measured along `z_{i-1}`      |
| `theta`   | joint angle | angle from `x_{i-1}` to `x_i`, measured about `z_{i-1}`         |

A useful mnemonic for which parameter belongs to which axis:

```
    a and alpha  are measured about / along  x_i        (the "new" axis)
    d and theta  are measured about / along  z_{i-1}    (the "old" axis)
```

**Exactly one of the four is the joint variable:**

- **Revolute joint** → `theta` varies, the other three are constants.
- **Prismatic joint** → `d` varies, the other three are constants.

In this library the stored `theta` (revolute) or `d` (prismatic) acts as a
constant *offset* added to the joint variable, so an arm can be zeroed at any
mechanical home position. See `Link.joint_values`.

> **Convention note.** This library uses the *standard* (distal) DH convention,
> where frame `{i}` is attached to the far end of link `i`. Craig's textbook
> uses a *modified* (proximal) convention with a different matrix and a
> different parameter indexing. The two are not interchangeable — a DH table
> copied from a datasheet must match the convention it was written for.

---

## 4. The DH transformation matrix

The transformation from frame `{i-1}` to frame `{i}` is four elementary
motions in sequence — rotate and slide about the old `z`, then slide and
rotate about the new `x`:

```
    T_{i-1}^{i}  =  Rot_z(theta) · Trans_z(d) · Trans_x(a) · Rot_x(alpha)
```

Multiplying those out gives the closed form implemented in `Link.transform`:

```
                  +-                                                    -+
                  |  c(th)   -s(th)c(al)    s(th)s(al)     a·c(th)       |
    T_{i-1}^{i} = |  s(th)    c(th)c(al)   -c(th)s(al)     a·s(th)       |
                  |    0        s(al)          c(al)          d          |
                  |    0          0              0            1          |
                  +-                                                    -+

    where  c(th) = cos(theta),  s(al) = sin(alpha),  etc.
```

Sanity checks worth doing by hand:

- Set every parameter to zero → the identity matrix.
- Set only `a` → pure translation `[a, 0, 0]`, no rotation.
- Set only `alpha = 90°` → the last column of `R` becomes `[0, -1, 0]^T`, i.e.
  the new `z` axis has been tipped onto the old `-y`.

Each of these is a test case in `tests/test_kinematics.py::TestLinkTransform`.

---

## 5. Worked example: the 2-DOF planar arm

Two revolute joints, both rotating about `z`, with unit-length links in the
x-y plane:

```
                                      * (x, y)   end-effector
                                     /
                             a2 = 1 /
                                   /
                   theta2 ->  [J2] O
                                  /
                          a1 = 1 /
                                /
       y                       /
       ^        theta1 ->  [J1] O
       |                        |
       +------> x             base
```

Both joint axes are parallel (`alpha = 0`, so `z_1` stays parallel to `z_0`)
and both frames sit in the same plane (`d = 0`). The DH table:

|  i  | a [m] | alpha [rad] | d [m] | theta [rad]     |
| :-: | :---: | :---------: | :---: | --------------- |
|  1  |  1.0  |     0.0     |  0.0  | `theta1` (var)  |
|  2  |  1.0  |     0.0     |  0.0  | `theta2` (var)  |

Substituting row 1 into the DH matrix, with `alpha = d = 0`:

```
              +-                          -+
              |  c1   -s1    0    a1·c1    |
    T_0^1  =  |  s1    c1    0    a1·s1    |
              |   0     0    1      0      |
              |   0     0    0      1      |
              +-                          -+
```

which is just a planar rotation plus a translation along the rotated `x` axis —
exactly what you would write down by inspection. `T_1^2` has the same form with
`theta2, a2`. Multiplying:

```
              +-                                        -+
              |  c12   -s12    0    a1·c1 + a2·c12       |
    T_0^2  =  |  s12    c12    0    a1·s1 + a2·s12       |
              |    0      0    1           0             |
              |    0      0    0           1             |
              +-                                        -+

    where  c12 = cos(theta1 + theta2),  s12 = sin(theta1 + theta2)
```

Reading off the last column gives the closed-form forward kinematics:

```
    x = a1·cos(theta1) + a2·cos(theta1 + theta2)
    y = a1·sin(theta1) + a2·sin(theta1 + theta2)
    z = 0
```

and the rotation block says the tip's orientation is simply `theta1 + theta2`.
Both facts are asserted against the library in the test suite.

**Spot check.** At `theta1 = 0, theta2 = 90°`: `x = 1 + 0 = 1`,
`y = 0 + 1 = 1`. Link 1 lies along `+x`, link 2 turns the corner and runs along
`+y`. Correct.

---

## 6. Forward kinematics

For an *n*-joint chain, compose the per-link transforms in physical order:

```
    T_0^n(q)  =  T_0^1(q1) · T_1^2(q2) · ... · T_{n-1}^n(qn)
```

```
     base            link 1            link 2                  tool
    {0} ---T_0^1---> {1} ---T_1^2---> {2} --- ... ---> {n} ---T_tool---> EE
```

The end-effector position is the last column of the product, and its
orientation is the upper-left 3×3 block. That is the whole of
`forward_kinematics`.

Note the direction of the problem: forward kinematics is a *function* — one
configuration in, one pose out, always well defined. The inverse problem
(pose in, configuration out) is where it gets hard: solutions may not exist
(outside the workspace), may not be unique (the elbow-up / elbow-down pair of
this 2-DOF arm), and generally have no closed form for an arbitrary chain.
This library implements the forward direction only.

---

## 7. The velocity Jacobian

Differentiating the forward kinematics with respect to time relates joint
*rates* to end-effector *velocity*. Collecting the partial derivatives gives
the geometric Jacobian:

```
    +-   -+                                   +-      -+
    |  v  |                                   |  J_v   |     v : linear  velocity (3x1)
    |     |  =  J(q) · qdot        J(q)  =    |        |     w : angular velocity (3x1)
    |  w  |                                   |  J_w   |     J : 6 x n
    +-   -+                                   +-      -+
```

Column *i* of `J` answers a concrete question: *if I drive joint i at 1 rad/s
and hold every other joint still, how does the end-effector move?* The top
three entries are the resulting linear velocity, the bottom three the angular
velocity.

The Jacobian shows up in four places you will care about:

| Use | Relation |
| --- | --- |
| Velocity control | `v = J · qdot` |
| Resolved-rate inverse kinematics | `qdot = J⁻¹ · v` (or `J⁺` for non-square `J`) |
| Static force / torque transfer | `tau = J^T · F` |
| Singularity analysis | rank and singular values of `J` |

The third one is the **principle of virtual work** in disguise, and it is worth
seeing why: virtual work done at the joints must equal virtual work done at the
tip,

```
    tau^T · dq  =  F^T · dx  =  F^T · (J · dq)      for all dq
    =>   tau = J^T · F
```

So the *same* matrix that maps velocities forward maps forces backward. A
configuration in which the arm cannot move its tip in some direction is also a
configuration in which it can resist an arbitrarily large force in that
direction with zero joint torque — the two statements are the same statement.

### Jacobian of the 2-DOF planar arm

Differentiate the closed form from §5 directly:

```
    dx/dtheta1 = -a1·s1 - a2·s12        dx/dtheta2 = -a2·s12
    dy/dtheta1 =  a1·c1 + a2·c12        dy/dtheta2 =  a2·c12
```

Both joint axes point along `+z`, so the angular rows are constant:

```
              +-                              -+
              |  -a1·s1 - a2·s12    -a2·s12    |   <- vx
              |   a1·c1 + a2·c12     a2·c12    |   <- vy
              |         0               0      |   <- vz
    J(q)  =   |         0               0      |   <- wx
              |         0               0      |   <- wy
              |         1               1      |   <- wz
              +-                              -+
```

`tests/test_kinematics.py::TestJacobian` checks the numerical Jacobian against
this matrix at random configurations.

---

## 8. Computing the Jacobian numerically

An analytic Jacobian must be re-derived for every new mechanism. A numerical
one works for any chain the forward kinematics can handle, which is the
trade this library makes.

**Linear rows.** Position is an ordinary vector function, so a central
difference applies directly:

```
    dp/dq_i  ~=  [ p(q + eps·e_i) - p(q - eps·e_i) ] / (2·eps)
```

**Angular rows.** This part needs care. Rotation matrices are not a vector
space — `dR/dq_i` is not itself an angular velocity, and subtracting two
rotation matrices does not produce a rotation. The angular velocity is
recovered from

```
    S(w_i)  =  (dR/dq_i) · R^T
```

where `S(w)` is the skew-symmetric matrix

```
            +-                -+
            |   0   -wz    wy  |
    S(w) =  |  wz     0   -wx  |
            | -wy    wx     0  |
            +-                -+
```

This is the matrix form of `Rdot = w × R`, the same relation behind the
transport theorem in rigid-body dynamics. The library averages the
skew-symmetric part when extracting `w`, which cancels the round-off that
finite differencing leaves in the symmetric part.

**Choosing the step size.** Two error sources pull in opposite directions:

```
    truncation error  ~  O(eps^2)             <- shrinks as eps shrinks
    round-off error   ~  O(eps_mach / eps)    <- grows  as eps shrinks
```

Balancing them puts the optimum near `eps_mach^(1/3) ≈ 6e-6` for float64,
which is why the default is `1e-6`. Central differences are used rather than
forward differences because they cost one extra evaluation per joint and buy
an order of accuracy (`O(eps^2)` instead of `O(eps)`).

In practice this reproduces the analytic Jacobian of the planar arm to about
1e-10.

---

## 9. Singularities

A **singularity** is a configuration where `J(q)` loses rank. Physically: some
end-effector velocity becomes unreachable no matter how the joints are driven.

For the 2-DOF planar arm, `J_v` is 3×2 — the `vz` row is identically zero — so
take the determinant of its nonzero 2×2 in-plane part:

```
    det(J_v)  =  (-a1·s1 - a2·s12)(a2·c12) - (-a2·s12)(a1·c1 + a2·c12)

              =  a1·a2·(s12·c1 - s1·c12)

              =  a1 · a2 · sin(theta2)
```

which vanishes at `theta2 = 0` and `theta2 = 180°` — independent of `theta1`,
as expected, since a rotation of the whole arm cannot change whether it is
degenerate.

```
    theta2 = 90 deg                theta2 = 0 (SINGULAR)
    well conditioned               links aligned

            * EE                                    * EE
            |                                      /
            |                                     /
            O                                    O
           /                                    /
          /                                    /
         O base                               O base

    tip can move in any               tip can ONLY move perpendicular
    direction in the plane            to the arm; radial motion is lost
```

At `theta2 = 0` the two links are collinear and the tip sits at maximum reach.
It can still swing perpendicular to the arm, but it cannot move *radially* —
it is already as far out as it can go. At `theta2 = 180°` the arm is folded
flat onto itself, the inner boundary of the workspace, and the same thing
happens.

Why this matters in practice: near a singularity, `qdot = J⁻¹ v` demands
enormous joint rates for modest tip motion. A controller that inverts `J`
naively will command joint velocities that saturate the actuators or crash the
machine. This is why manipulators are given `pi/6`-ish elbow limits rather than
being allowed to fully straighten.

### Measuring the distance to a singularity

Testing `det(J_v) == 0` is numerically fragile. Better measures:

| Measure | Definition | Reading |
| --- | --- | --- |
| Smallest singular value | `sigma_min(J)` | distance to rank deficiency |
| Manipulability (Yoshikawa) | `w = sqrt(det(J·J^T)) = prod(sigma_i)` | volume of the velocity ellipsoid |
| Condition number | `sigma_max / sigma_min` | velocity amplification |

The **manipulability ellipsoid** is the geometric picture: map the unit ball of
joint rates `||qdot|| <= 1` through `J` and you get an ellipsoid of reachable
tip velocities. Its principal axes are the singular vectors, its semi-axis
lengths the singular values. At a singularity, one axis collapses to zero and
the ellipsoid flattens into a disc — the arm has lost a whole direction:

```
    well conditioned              approaching singular            singular

        .-''''-.                       .------.
      .'        '.                    (        )                 ----------
     (            )                    '------'
      '.        .'
        '-....-'

     w large, round              w small, flattened          w = 0, collapsed
```

### A subtlety this library handles explicitly

For the 2-DOF planar arm with the elbow straight, `det(J_v) → 0` — clearly
singular. But the **full 6×2** Jacobian keeps full column rank, because both
joints still contribute an independent-looking `wz` row. Testing only
`sigma_min(J)` would report this textbook singularity as healthy.

So `analyze_singularity` checks **both** blocks, and flags the configuration if
either the full twist map or the translational map degenerates. The converse
caveat is documented in the code: a pure-orientation mechanism such as a
spherical wrist has `J_v ≡ 0` and will always be flagged, which is technically
true for the translational task but rarely what you want.

---

## 10. Where this goes next

Natural extensions, roughly in order of difficulty:

- **Inverse kinematics.** Closed form for the 2-DOF arm (law of cosines gives
  the elbow-up/elbow-down pair); damped least squares `qdot = J^T(J J^T +
  k²I)⁻¹ v` for the general case, which degrades gracefully at singularities
  instead of blowing up.
- **Trajectory generation.** Cubic or quintic joint-space polynomials with
  velocity and acceleration continuity at the waypoints.
- **Dynamics.** The Jacobian is already the bridge — `tau = J^T F` handles
  statics, and recursive Newton–Euler or the Lagrangian formulation
  `M(q)qddot + C(q,qdot)qdot + g(q) = tau` extends it to the full equations of
  motion.
- **Analytic Jacobian.** Compare against the numerical one as a correctness
  check and a speed-up: column *i* of a revolute joint is
  `[z_{i-1} × (p_n − p_{i-1}); z_{i-1}]`, all of which
  `frame_transforms` already returns.

---

## References

- Craig, *Introduction to Robotics: Mechanics and Control* — the standard text;
  note it uses the **modified** DH convention.
- Spong, Hutchinson & Vidyasagar, *Robot Modeling and Control* — uses the
  **standard** convention this library implements.
- Siciliano, Sciavicco, Villani & Oriolo, *Robotics: Modelling, Planning and
  Control* — thorough treatment of Jacobians and singularities.
- Yoshikawa, T. (1985). "Manipulability of Robotic Mechanisms."
  *International Journal of Robotics Research*, 4(2), 3–9.
