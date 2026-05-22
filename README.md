### Youyang Dong s5801939@bournemouth.ac.uk

## Project
A houdini HDA that optimizes the creation workflow for designing Plush toy / Inflatable toy / balloon

It combines Houdini-based procedural modeling and Python SOP tools with numerical simulation, finite element methods, sparse linear algebra, and nonlinear optimization.
The project uses Houdini as the interactive design environment and Python/NumPy/SciPy as the computational backend for generating optimized 2D inflatable structure patterns.


## Instructions for use
    Left Click / Drag: Add a new point to the current curve
    Shift + F: Finish the current curve without closing it
    Shift + L: Close the current curve and finish it
    Shift + X: Delete the last point
    Shift + C: Clear all points

After completing a line segment, drag its points to adjust the position of the segment.

---Please turn off simulation and optimization before drawing (it's also faster to also turn off segmentation)---

To adjust the simulation parameters, dive into the Core node inside the HDA
and modify the settings under the '---4. Read parameters---' section around line 158-166.
These parameters control both the forward finite element simulation and the optimization algorithm.
## Installation
Require: Houdini 20.5+, numpy, scipy. 

#### Install via Houdini Package
The `InflatableDesigner` folder located in the project's root directory is a Houdini package. Simply navigate to this directory in your terminal and run the installation script:

    cd InflatableDesigner
    python install.py
    
### Install Required Packages

Linux:

```bash
/opt/hfs21.0.xxx/bin/hython -m pip install numpy scipy
```

macOS:

```bash
/Applications/Houdini/Houdini21.0.xxx/Frameworks/Houdini.framework/Versions/Current/Resources/bin/hython -m pip install numpy scipy
```

## Tech Stack

This project is built with **NumPy**, **SciPy**, and **Pytest**.

The core algorithmic ideas include
 **Tension Field Theory**, 
 **Constant Strain Triangle FEM**, 
 **Newton-based equilibrium solving**, 
 **SQP-style pattern optimization**, 
 seam projection, mesh segmentation, and 2D panel flattening.

## Current Problem
The current version relies on CPU-based single-threaded computation, resulting in relatively slow simulation speeds.
When running on the lab computers, simulating a 700-polygon sphere takes approximately 5-10 minutes,
while a 12,000-polygon case requires over 30 minutes

Currently, the demo has only been tested for simulation and optimization on simple spheres (balloons). The algorithm cannot yet properly handle models with cross-cuts. Furthermore, when testing on complex meshes (such as the Houdini rubber toy), the computation fails due to errors in identifying the cut patches.

## Future Work:

1. Performance Acceleration: Speed up the algorithm by exploring multi-threading or GPU computation.

2. Tool Enhancements: Add mirror and center functionalities to the cutting tool.

3. Cross-Cut Simulation: Resolve the issue where intersecting seams (cross-cuts) cannot be simulated correctly.

4. Complex Mesh Recognition: Fix the patch ID recognition errors that occur when processing complex models.

## Paper: 
https://studios.disneyresearch.com/wp-content/uploads/2019/03/Designing-Inflatable-Structures.pdf

##

```mermaid
graph TD
    %% Define Styles - 灰阶配色
    classDef input fill:#e0e0e0,stroke:#5a5a5a,stroke-width:1.5px,color:#2a2a2a;
    classDef process fill:#cfcfcf,stroke:#4a4a4a,stroke-width:1.5px,color:#1f1f1f;
    classDef output fill:#bdbdbd,stroke:#3a3a3a,stroke-width:1.5px,color:#171717;

    %% Pipeline Nodes
    subgraph Input [1. Input Phase]
        A[3D Toy Model <br/>by 3D Artist] 
        B[Seam Patterns Drawn <br/>on Surface by Designer]
    end
    subgraph Processing [2. Core Algorithm & Simulation]
        C[Data Integration]
        D[Forward FEM Simulation <br/> Inflation Behavior ]
        E[Compute Material <br/> Stretching Energy]
        F[Inverse Computation <br/> & Shape Optimization]
    end
    subgraph Output [3. Output & Manufacturing]
        G[Optimized 3D Mesh / 2D Patterns]
        H[Export SVG Files]
        I([Physical Material Cutting <br/> & Real Production])
    end

    %% Connections
    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I

    %% Apply Styles
    class A,B input;
    class C,D,E,F process;
    class G,H,I output;
```
