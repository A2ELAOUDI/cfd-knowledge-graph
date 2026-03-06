# CFD Ontology — Design Notes

## Overview

`cfd_ontology.ttl` is an OWL2 ontology in Turtle syntax that formalises knowledge about
Computational Fluid Dynamics simulations. It covers the full chain from physical phenomena to
numerical choices to common errors and their fixes.

## Base URI

```
http://cfd-ontology.org/cfd#
prefix cfd:
```

## Class Hierarchy

```
owl:Thing
├── cfd:CFDSimulation
│   ├── cfd:OpenFOAMCase
│   └── cfd:FluentCase
├── cfd:Solver
│   ├── cfd:SteadySolver          (simpleFoam)
│   ├── cfd:TransientSolver       (pimpleFoam)
│   │   └── cfd:MultiphaseSolver  (interFoam)
│   └── cfd:CompressibleSolver    (rhoPimpleFoam)
├── cfd:BoundaryCondition
│   ├── cfd:InletBC
│   ├── cfd:OutletBC
│   ├── cfd:WallBC
│   └── cfd:SymmetryBC
├── cfd:PhysicalPhenomenon
│   ├── cfd:Turbulence            (RANS_turbulence)
│   ├── cfd:MultiphaseFlow        (VOF_multiphase)
│   ├── cfd:SpeciesTransport
│   ├── cfd:PorousMedia           (DarcyForchheimer)
│   ├── cfd:ChemicalReaction      (CO2_dissolution)
│   └── cfd:HeatTransfer
├── cfd:NumericalScheme
│   ├── cfd:TemporalScheme        (Euler, backward)
│   ├── cfd:ConvectionScheme      (vanLeer, linearUpwind, upwind)
│   ├── cfd:GradientScheme        (GaussLinear, GaussLimitedLinear)
│   └── cfd:LaplacianScheme
├── cfd:Error
│   ├── cfd:DivergenceError
│   │   └── cfd:CourantNumberViolation
│   ├── cfd:OscillationError
│   ├── cfd:MeshQualityError
│   └── cfd:ConvergencePlateau
├── cfd:Fix
└── cfd:Parameter
```

## Object Properties

| Property | Domain | Range | Description |
|---|---|---|---|
| `uses_solver` | CFDSimulation | Solver | Solver employed |
| `has_boundary_condition` | CFDSimulation | BoundaryCondition | BC applied |
| `models_phenomenon` | CFDSimulation | PhysicalPhenomenon | Physics modelled |
| `uses_scheme` | CFDSimulation | NumericalScheme | Discretisation used |
| `may_cause_error` | Solver | Error | Potential failure mode |
| `is_fixed_by` | Error | Fix | Resolution action |
| `requires_parameter` | PhysicalPhenomenon | Parameter | Needed input |
| `recommended_for` | Solver | PhysicalPhenomenon | Best-match phenomenon |
| `appropriate_for` | NumericalScheme | PhysicalPhenomenon | Suitable application |

## Data Properties

| Property | Domain | Type | Example |
|---|---|---|---|
| `residual_threshold` | Error | xsd:float | 1e-4 |
| `Reynolds_number` | CFDSimulation | xsd:float | 50000 |
| `porosity` | PorousMedia | xsd:float | 0.45 |
| `viscous_resistance` | PorousMedia | xsd:float | 3.5e8 |
| `inertial_resistance` | PorousMedia | xsd:float | 2.1e4 |
| `max_courant_number` | TransientSolver | xsd:float | 0.5 |
| `under_relaxation_factor` | Solver | xsd:float | 0.7 |

## Key Individuals

### Solvers
- `cfd:interFoam` — VOF multiphase (OpenFOAM)
- `cfd:simpleFoam` — Steady RANS (OpenFOAM)
- `cfd:pimpleFoam` — Transient PIMPLE (OpenFOAM)
- `cfd:rhoPimpleFoam` — Compressible PIMPLE (OpenFOAM)
- `cfd:fluent_species_solver` — Reactive species (Fluent)

### Schemes
- `cfd:vanLeer` — TVD convection for VOF
- `cfd:linearUpwind` — Second-order upwind
- `cfd:Euler_ddt` — First-order implicit time
- `cfd:GaussLinear` — Second-order gradient

### Errors & Fixes
| Error | Fix |
|---|---|
| FPE_divergence | ReduceMaxCo, ReduceTimeStep |
| HighCourantNumber | ReduceMaxCo, ReduceTimeStep |
| PressureOscillation | AddNonOrthCorrector, SwitchSolverPCG |
| SpeciesPlateau | ReduceURF, ImproveSpeciesCoupling |

## Why OWL2 vs RAG?

A SPARQL query `?solver cfd:recommended_for cfd:VOF_multiphase` returns only solvers
explicitly typed as suitable for VOF — no false positives. RAG with a vector similarity search
might retrieve documentation about `pimpleFoam` (also transient) as a false positive simply
because it appears near VOF text in the corpus.

Ontology-based recommendations are:
- **Exact**: property chains, class constraints, OWL reasoning
- **Explainable**: every triple has a URI and a provenance
- **Composable**: multi-hop queries (`?solver → may_cause_error → ?error → is_fixed_by → ?fix`)
