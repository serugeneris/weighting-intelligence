# AW + AY · Where does “smaller” go?

**On these prompts, block 6 is where changing the adjective alone usually stops being enough.** By block 8, changing the internal states at later positions together usually reverses the decision. The strongest evidence involves both the end of the instruction and the formatting around the answer choices. A state at a space or period can contain information about earlier words.

[Original pilots](../av-bc/README.md) · [All counts and score margins](summary.csv) · [Interventions](../../../scripts/trace_aw_ay.py) · [Recompute summary](../../../scripts/report_aw_ay.py)

## Trace the decision

Take “Choose the smaller number” with A = 95 and B = 64. Run the same task with “larger.” Within a pair the only token that changes is the adjective. Copy a selected set of hidden states from one run into the other, then let the rest of the network run normally. Count how often A beats B in place of B, and vice versa. All baselines scored 48/48. Blocks are zero-based, with measurements after the indicated block.

| Block | 4B adjective | 4B later positions | 2B → 4B adjective | 2B → 4B later positions |
|---|---:|---:|---:|---:|
| 4 | 48 | 0 | 48 | 0 |
| 5 | 48 | 0 | 48 | 0 |
| 6 | 16 | 32 | 12 | 36 |
| 7 | 11 | 37 | 2 | 45 |
| 8 | 9 | 38 | 2 | 46 |

Each cell counts reversals out of 48. Native 4B uses the opposite word in the **same** language. In the mapped experiment the recipient text stays identical within a pair. Only the state inserted at the adjective after block 4 changes. The donor is a translated adjective from Qwen3.5-2B block 3, projected with the [AY map](../av-bc/README.md) trained without the six target words. The later computation in both columns happens inside the 4B. The first AW experiment directly substituted a foreign adjective at each depth, a different intervention.

The word and later-position swaps are complementary hybrids. With both directions tested, one hybrid is also the reverse-direction counterpart of the other. Their counts are dependent and need not sum to 48 because of ties. Swapping from the adjective through the end at block 8 flipped 48/48, while swapping only earlier positions flipped 0/48. In the native 2B, later positions flipped 9/48 at block 5, 28/48 at 6, 25/48 at 7 and 28/48 at 8. The smaller model shows a less complete shift. Matching block indices across depths is approximate.

## What carries the effect?

Blocks 5 and 6 use Gated DeltaNet. Its four-token causal filter allows one position to influence the three following positions directly. Its recurrent update also carries information forward. To separate them, change what the adjective sends through each route while restoring its original output at the end of each block. We do this on the full sequence with no reuse of generation caches.

| Adjective contribution exchanged in blocks 5 and 6 | Native 4B flips | Mapped flips | Native mean margin | Mapped mean margin |
|---|---:|---:|---:|---:|
| Neither | 0 | 0 | 6.39 | 6.63 |
| Local filter only | 8 | 20 | 4.81 | 0.35 |
| Recurrent update only | 0 | 0 | 6.43 | 6.71 |
| Both | 32 | 36 | −1.59 | −2.98 |

Positive margin favors the original choice. The extra drop beyond adding the two separate effects is 6.44 logits for native and 3.41 for mapped, calculated as local + memory − both − baseline from unrounded means. This tests interaction at the final output. Nonlinear computations later in the model can contribute. In native 4B most of this contrast came from English and French. Spanish was close to zero.

For native 4B, exchanging both routes in just one of the two blocks yielded 0/48 for either block. Exchanging the local route at block 5 plus both routes at block 6 recovered 32/48. Keeping the recurrent change but restricting the local contribution to the very next position also recovered 32/48. Skipping that position and keeping the farther local contributions instead yielded 0/48. This is a route into the computation. Replacing the next position's final state alone was insufficient in the wording tests.


For AY, the combination of the block 5 local route and both block 6 routes reversed 36/48. Limiting local contributions to the immediate neighbor while retaining the recurrent change did too. Here block 6 alone flipped 23/48, a difference from native 4B worth retaining. The native run includes preexisting differences at later positions before block 5. In AY the two inputs are identical up to the transplant. The projection may create states unlike those in ordinary inference.

## Where does it show up by block 8?

The *tail* is the part of the instruction following the adjective. It is “ number.” in English, “ nombre.” in French and just a period in the original Spanish template. Between the instruction and the options is a shared task heading. An option such as “A: 95” consists of the label, punctuation, a space and two digits, followed by a newline. We exchange states at these positions while leaving the visible text unchanged.

| Positions exchanged after block 8 | Native 4B | Mapped |
|---|---:|---:|
| Everything after the adjective | 38 | 46 |
| Instruction tail alone | 6 | 4 |
| Option lines alone | 0 | 0 |
| Everything later except the instruction tail | 1 | 7 |
| Everything later except the option lines | 8 | 12 |
| Tail + option lines | 32 | 33 |
| Tail + four digits | 7 | 6 |
| Tail + A and B letters | 6 | 4 |
| Tail + both colons | 32 | 32 |
| Everything later except both colons | 8 | 13 |

**The second marker stood out.** Both colon states together without the tail changed 0/48. Adding the first colon to the tail changed 6/48, exactly the tail-only count. Adding the second changed 32/48, including both orders for every English and French pair-rule combination and none of the Spanish cases. For AY the analogous first and second results were 4 and 32. At the second colon the model has seen A's value but cannot yet see B's value. The hidden state there could be combining the instruction with the first operand. This does not establish that the model has already computed the winner.

| Native 4B option format | Tail + first marker | Tail + second marker | Later positions except both markers |
|---|---:|---:|---:|
| `A: 95` and `B: 64` | 6 | 32 | 8 |
| `A) 95` and `B) 64` | 0 | 32 | 8 |
| `A= 95` and `B= 64` | 6 | 6 | 32 |

Every unpatched format was correct on 48/48 trials. With equals signs the effect survives elsewhere. The CSV fields `colon-tail` and `no-colon` refer to the corresponding option markers in each format. The intervention always swaps hidden states between otherwise matched runs within a format. Changing the printed marker by itself did not flip the answer.

**Replication target.** Hold A fixed while independently varying B above and below it. Cross the comparator with operand identity in the donor. Test whether the second-marker state changes the threshold for choosing B, and whether markers behave similarly for nonnumeric comparisons. This would help separate rule, first-value and answer-position information.

**Wording check.** We noticed the native later-position swap at block 6 flipped 16/16 English, 16/16 French and 0/16 Spanish choices. We then took four new pairs and tested each in every language with both orders and both rules. The templates ended with an adjective followed either by the noun for “number” and a period or by just a period. All six variants had perfect baseline choices. With the noun, swapping all later states reversed 48/48 at block 6. Without it, 16/48. At block 8 the corresponding counts were 48 and 46. Moving or removing the noun changes sequence length, grammatical form and the filter's alignment. The data support wording-dependent timing. They do not isolate noun meaning as the reason.

## Design and replication

- The core sample has 12 fresh two-digit pairs, each evaluated under both rules and both number orders. Four pairs belong to each recipient language. Each of six language directions uses two pairs. Both orders are required for the stricter count in the summary (24 pair-rule combinations). All tests use Qwen3.5, Apple GPU, bfloat16, Torch 2.15.0, Transformers 5.22.1. No Colab spend. These are constrained next-token scores. The calculation does not inspect free-form answers.
- Initial tests compare word, downstream complement and whole-state swaps, grouped positions and replacement of attention outputs. Wording, finer positions, punctuation and path splits were chosen after seeing results. The follow-ups reuse the original data except for the wording check. A successful patch measures sensitivity to that intervention. A null result cannot exclude redundant routes. No independent model family or task was tested.
- Neon medium reviewed four design questions and one interpretation question via agy. The review prompted matched positions, both orders, opposing donors, control patches, and checking interaction on logit margins. No LLM graded these answers.
- Each CSV contains both candidate logits. Language indices 0/1/2 denote English, Spanish and French, rule 0/1 denotes smaller/larger, and key 0/1 denotes A/B. Source is used only in mapped runs. In mapped trials the visible adjective uses pair index modulo two and the key follows the donor. Strict reversals require a positive baseline margin and negative patched margin. Zero is a tie. The unit of replication is the number pair, with just three adjective contrasts. All layers and interventions are in [summary.csv](summary.csv).
- The `state` operation replaces selected residual positions after a block. `mixer` replaces the attention module's output before residual addition. `all` does this for every block following the starting block through block 8. `omit` leaves one module to run normally. `path` stops replacements at the indicated block. In `routes` and `joint` runs we recompute the convolution with the paired adjective's projected input. We select the alternative output at future positions for local effects and at the word for recurrent effects, exchanging the update and decay gates at the word for the latter. Downstream recurrent processing remains active in either case. In joint rows the left and right terms denote blocks 5 and 6. The `nextmem` and `farmem` rows include the recurrent change and restrict the local change to the next token or the remaining future tokens, respectively.
- Use the [cached model versions](../av-bc/README.md#audit-and-reproduction) and run the commands below from the root. The first stage rebuilds the original AY 2B donor file if absent. The 4B fit withholds all six adjectives and uses the same two frames and 92 training words as AY. These commands regenerate the scores. To verify the archived counts without loading models, run just the test.

```sh
set -e
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
test -f runs/av-bc/bridge.pt || .venv/bin/python -m scripts.exp_av_bc small
for stage in 4 2 syntax routes detail joint markers punctuation; do
  .venv/bin/python -m scripts.trace_aw_ay "$stage"
done
.venv/bin/python -m scripts.report_aw_ay
.venv/bin/python -m pytest -q tests/test_aw_ay_trace.py
```
