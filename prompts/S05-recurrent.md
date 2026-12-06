# S05: `recurrent` (wave 2)

Follow `prompts/_domain.md` with `<name>` = `recurrent`.

**Allowed imports:** `neural`, `datasets`.

**Notes:**
- Each linear-recurrent model (linear attention, RetNet, Mamba, Mamba-2, DeltaNet) gets both a recurrent form and a parallel or chunked form, and a test asserts they are numerically equal.
- Use associative recall and induction tasks from `datasets` to show where each model fails or succeeds compared with softmax attention.
- Mamba: write the selective scan as a plain NumPy scan, with no custom kernels.
- Titans and the 2026 'exact flow linear attention' entry are [check] entries. Confirm them against the primary source; if the mechanism cannot be confirmed, swap the entry.
