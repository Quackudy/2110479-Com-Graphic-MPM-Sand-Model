# Paper and mathematics

1. **Follow One CK-MPM Step** follows the solver from the C++ command through
   each GPU pass. It includes source excerpts, line numbers, and the three
   grid storage layouts. [PDF](simulation_walkthrough.pdf) · [Typst](simulation_walkthrough.typ)
2. **Paper-to-Code Map** connects paper sections and equations to the
   current shader and C++ functions. [PDF](paper_code_map.pdf) · [LaTeX](paper_code_map.tex)
3. **Mathematical Foundations and Derivations** starts with derivatives and
   Jacobians, then builds up to Nanson's formula, stress, weak forms, MPM,
   CK weights, affine transfers, MLS, and sand plasticity. [PDF](math_foundations.pdf) · [LaTeX](math_foundations.tex)

Start with the walkthrough to follow the simulation. Use the foundations if
an equation feels unfamiliar. Each section lists its prerequisites and
includes a derivation or worked check.
Numbered equations in the learning guide are local to that document. References
such as “paper Eq. (2)” explicitly refer to the CK-MPM paper.

The documents distinguish standard mathematics, paper results, implementation
choices and unresolved convention checks. In particular, the MLS stress/moment
matrix ordering and printed paper Eq. (17) are not assumed equivalent to the
current author-derived shader expressions.

## Build

From the project root, build the walkthrough with Typst. The build reads
excerpts and line numbers from the source tree.

```sh
typst compile --root . docs/paper_math/simulation_walkthrough.typ
```

With a LaTeX distribution providing `pdflatex`, `amsmath`, `amssymb`, `geometry`,
`booktabs`, `longtable` and `hyperref`:

```sh
cd docs/paper_math                 # From vulkan-starter
pdflatex -halt-on-error math_foundations.tex
pdflatex -halt-on-error math_foundations.tex
pdflatex -halt-on-error paper_code_map.tex
pdflatex -halt-on-error paper_code_map.tex
```

Two passes resolve contents, cross-references and table widths. PDFs appear
beside the sources. Auxiliary files are ignored by Git; PDFs are included with
the documentation. Keep both PDFs in this
folder for their companion/source links to resolve. PDF viewers may require
approval before opening relative source-file links.

The local paper is `../../../CK-MPM Paper.pdf`; source links use paths relative
to the Vulkan project root. The `third_party/CK-MPM` submodule supplies the author
source links. Bibliographies include primary papers and continuum-mechanics
teaching references.

The PDFs can also be rebuilt with Tectonic, which handles repeated passes
automatically:

```sh
tectonic math_foundations.tex
tectonic paper_code_map.tex
```

Regenerate both PDFs after editing their sources.
