# S01c: `neural` history, gallery and exercises (part 3 of 3)

Domain: `neural`, using `prompts/_domain.md`, except that the engine code is already
done and frozen. Do not change any `neural` code. If an example needs a breakthrough's
mechanism that the engine lacks (for example the perceptron rule, ADALINE, Glorot or He
init comparisons, batch norm, or gradient checkpointing), implement it in
`generativeaikit/neural/systems/history/` as small standalone modules with tests. That folder
is yours. Do not change the frozen API names.

Notes:
- XOR (Minsky and Papert) and universal approximation need only a 2D toy grid.
- Vanishing gradients: plot the gradient norm per layer for tanh against ReLU,
  for depths 2 to 20.
- Residual networks: show the same depth sweep with and without skip connections.
