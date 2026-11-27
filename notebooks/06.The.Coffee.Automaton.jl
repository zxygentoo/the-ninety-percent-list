### A Pluto.jl notebook ###
# v1.0.4

using Markdown
using InteractiveUtils

# ╔═╡ 22410ae8-1d18-5904-bdb8-29f4c76c856d
begin
    using CairoMakie, PlutoUI
    using Random
end

# ╔═╡ a280d3b4-586c-5857-9c1a-bad04fb4be60
md"""
# The Coffee Automaton

*Entropy only rises. Does complexity rise and then fall?*

**Prerequisites**

- [Notebook 02](https://zxygentoo.github.io/the-ninety-percent-list/02.Kolmogorov.Complexity.and.Algorithmic.Randomness.html), or the idea that ``K(x)`` is the length of the shortest program that prints ``x``.
- [Notebook 03](https://zxygentoo.github.io/the-ninety-percent-list/03.A.Tutorial.Introduction.to.the.Minimum.Description.Length.Principle.html), or the idea of a two-part code: a model, then the data given the model.

---
"""

# ╔═╡ 283d26b1-2f3f-425b-98e1-474203e2f138
md"Which of these three cups is the most complex, or the most interesting?"

# ╔═╡ 1f2ee96b-c3ba-5cac-a0c9-d913c520bbbb
md"""
Entropy says the last; it only ever rises, after all.

Our eyes might say the middle one. The first and the last take a sentence each to describe; the middle one takes a map of every tendril. Whatever we perceive rises and then falls. Is it a real quantity, or only a quirk of human minds?

Sean Carroll posed this question in [a talk](https://www.slideshare.net/seanmcarroll/setting-time-aright) at FQXi's *Setting Time Aright* conference, which Scott Aaronson attended. A few weeks later, under a tongue-in-cheek title, [*The First Law of Complexodynamics*](https://scottaaronson.blog/?p=762), Aaronson blogged an answer that borrows from Kolmogorov, and a simulation to test it. That simulation became a paper in 2014, [*The Coffee Automaton*](https://arxiv.org/abs/1405.6903), by Aaronson, Carroll and Lauren Ouellette. It found the hump: complexity rising, then falling.

In this notebook, we'll build the same cup and try to find the same hump. Then we'll ask the question the paper couldn't settle: is the hump in the cup, or in the ruler?
"""

# ╔═╡ 6254f1a3-8068-58e9-bf10-dd7288275cf8
TableOfContents()

# ╔═╡ 880205f2-cfb0-5bdb-8603-cfbf30231f65
md"""
## Structure and noise

### Two parts, again

[Notebook 02](https://zxygentoo.github.io/the-ninety-percent-list/02.Kolmogorov.Complexity.and.Algorithmic.Randomness.html) measured a string by its shortest description, ``K(x)``. [Notebook 03](https://zxygentoo.github.io/the-ninety-percent-list/03.A.Tutorial.Introduction.to.the.Minimum.Description.Length.Principle.html) split a description in two: a setting of a small machine's knobs, and a codeword the machine turns back into the string. [Notebook 04](https://zxygentoo.github.io/the-ninety-percent-list/04.Keeping.Neural.Networks.Simple.by.Minimizing.the.Description.Length.of.the.Weights.html) split a network's bill the same way, into weights and misfits. Each time, we wanted the shortest total.

But the total can't tell a cup from coin flips. A run of fair coin flips has about the largest ``K`` there is for its length, and nothing about it is interesting: "it's random" says everything worth knowing. Kolmogorov noticed this in the 1970s, with what is now called his [structure function](https://en.wikipedia.org/wiki/Kolmogorov_structure_function). To see structure, we look not at the total, but at how it splits.
"""

# ╔═╡ 2d5a2166-6eef-5d23-b56d-4d6579bf7df2
md"""
### The machine and its input

Think of a description as a machine and its input: the machine reads the input and prints ``x``. The split is ours to choose. "Print the input" is a tiny machine that needs all of ``x`` as input; a machine that knows ``x``'s patterns needs less. Each regularity we build into the machine saves input bits, so we keep building as long as the total shrinks.

When no regularity is left, the input is a list of choices no machine could have predicted: which of the machine's possible outputs ``x`` happens to be. All we can do is feed it in as it is. That is the split: the machine holds ``x``'s *structure*, the input its *randomness*. The size of the smallest machine that leaves only randomness is ``x``'s *sophistication*.

Sophistication is low at both ends:

- All cream on top: a tiny machine, and no input.
- Fully mixed, like coin flips: "print the input", with everything in the input.

Only something in between, with plenty of structure that won't summarize, needs a big machine.

To make this precise, we use the simplest kind of machine: a set ``S`` that contains ``x``, which we'll call a *model*. It lists its members in a fixed order, and its input is ``x``'s position in the list. A description through ``S`` costs ``K(S) + \log_2 |S|`` bits: the model, then the index. When nothing names ``x`` more cheaply than that index, ``x`` is a *generic* member of ``S``.

No two-part description beats ``K(x)``, and even the best runs a little over: the split costs a few bits, for the seam between the parts. So we allow a slack of ``c`` bits, and look for the smallest model whose description comes within ``c`` of ``K(x)``. Its size is the sophistication. The slack must stay small: once it covers the bits ``x`` compresses by, the lazy model "every string of this length" qualifies, and sophistication collapses to almost nothing.

!!! info "Sophistication"
    ```math
    \operatorname{soph}_c(x) = \min_S \bigl\{\, K(S) \;:\; x \in S,\;\; K(S) + \log_2 |S| \le K(x) + c \,\bigr\}
    ```

    ``K(S)`` is the length of the shortest program that prints the members of ``S`` and stops. Within the slack, ``x`` is generic in its model: a shortcut through the index would describe ``x`` in fewer than ``K(x)`` bits. Koppel's original definition uses a machine and its input (see [Antunes and Fortnow](https://lance.fortnow.com/papers/files/soph.pdf), Definition 2.6); the paper ([§2.2](https://arxiv.org/html/1405.6903v1#S2.SS2)) uses sets.
"""

# ╔═╡ 21739154-dbe7-5b82-9689-a16e13f3ea96
md"""
### Entropy and complexity

Physics has two parts of its own. A [*microstate*](https://en.wikipedia.org/wiki/Microstate_(statistical_mechanics)) is the cup down to the last molecule. A *macrostate* is what we can measure without seeing molecules: cream on top and coffee below, say. Countless microstates look alike, and the macrostate is the set of them all. [Boltzmann's entropy](https://en.wikipedia.org/wiki/Boltzmann%27s_entropy_formula) counts them: it is ``\log W``, where ``W`` is the number of microstates in the macrostate.

So a macrostate is a model, and picking out the microstate is the index's job. Then the two parts give Carroll's two curves. The index is the *entropy*: ``\log_2 |S|`` is Boltzmann's ``\log W``. The model's size is the *complexity*.
"""

# ╔═╡ 44d388bf-a189-53cd-bd74-aae07e13b919
md"""
## The cup

Our cup is a grid of 100 × 100 cells, cream (1) in the top half and coffee (0) below.

At each step, we pick two neighbouring cells that differ and swap them (walls at the top and bottom; left and right wrap around).
"""

# ╔═╡ 8c19fde0-d47b-5170-81f6-cdbe285150e2
"A cup of `n` × `n` cells: cream (1) above the line, coffee (0) below it. The line is level, halfway down, unless given."
cup(n; line = _ -> n ÷ 2) = [i <= line(j) for i in 1:n, j in 1:n]

# ╔═╡ 87cf532c-7c2f-5f8a-980a-87fb12d1ace1
"""
    mix!(grid, swaps, rng)

Swap random pairs of differing neighbours, `swaps` times, and return how many pairs it tried. Walls at the top and bottom, wrapped left to right.

It picks a cell and its right or lower neighbour, and skips the pair when the neighbour is past the bottom wall or the two cells agree. That is the same as picking a random differing pair.
"""
function mix!(grid, swaps, rng)
    n = size(grid, 1)
    done, tried = 0, 0
    while done < swaps
        tried += 1
        i, j = rand(rng, 1:n), rand(rng, 1:n)
        a, b = CartesianIndex(i, j), rand(rng, Bool) ? CartesianIndex(i, mod1(j + 1, n)) : CartesianIndex(i + 1, j)
        checkbounds(Bool, grid, b) && grid[a] != grid[b] || continue
        grid[a], grid[b] = grid[b], grid[a]
        done += 1
    end
    tried
end

# ╔═╡ b5a6be33-c0e4-5e5d-935d-8f6cc0af25fe
"The grid after each of `times` swaps, all from one run, starting from `start`, and how many pairs had been tried by then."
function history(start, times; seed = 1)
    rng, grid = Xoshiro(seed), copy(start)
    steps = map(diff([0; times])) do Δ
        tried = mix!(grid, Δ, rng)
        (copy(grid), tried)
    end
    first.(steps), cumsum(last.(steps))
end

# ╔═╡ 93552d1e-6365-5451-9ec1-1f7521308a02
md"""
We mix the cup for 40 million swaps and keep its history: a snapshot every 500,000 swaps.
"""

# ╔═╡ 865abaf3-04ed-5edd-8e10-77ffc026490e
N = 100

# ╔═╡ 9f2c268c-8700-5753-aeb2-325ae8e11312
TIMES = 0:500_000:40_000_000

# ╔═╡ 8b469dda-5ba6-5b91-8b58-5242402c8992
HISTORY, TRIED = history(cup(N), TIMES);

# ╔═╡ 54f09c01-a1ce-497b-aeab-9f3379f9889d
md"And here is what it looks like at the start, partway through and at the end. Unlike the photo's middle cup, ours grows no tendrils; we'll come back to why at the end:"

# ╔═╡ 95d1e9f6-b395-5e59-bc71-38b7cdd42cf8
GRAIN, LEVELS = 5, 3

# ╔═╡ 4e47fd86-d45d-5f08-84d9-76d33547e2d2
md"""
## The view from across the room

A model throws information away: it says only what all its grids share, and leaves the index to say which one is ours. That's what lets complexity fall. A model that kept everything would be the cup alone, all model and no index, and its size would climb as the cup mixes and never come down. A good model of the mixed cup says "evenly mixed", and leaves to the index which cells hold the cream.

The best model throws away exactly the randomness, but finding it means computing ``K``, which is famously uncomputable ([notebook 02](https://zxygentoo.github.io/the-ninety-percent-list/02.Kolmogorov.Complexity.and.Algorithmic.Randomness.html)). A cheap model has to settle what to throw away in advance, by some fixed rule.

Carroll gave such a rule in [the comments](https://scottaaronson.blog/?p=762#comment-28584) on Aaronson's post: complexity should be "the Kolmogorov complexity of the description of each *macrostate*", with the macrostates fixed in advance by what an observer can see. However long we stare at a cup, he wrote, "we're not going to end up specifying the microstate by measuring the position and momentum of every single molecule. Our eyes just don't work that way."

What our eyes do see is the *macrostate*. From across the room, the cup is a picture: patches of cream, of coffee, and of the shades between. The paper ([§5.1](https://arxiv.org/html/1405.6903v1#S5.SS1)) draws that picture by blurring the grid and rounding each blurred cell to one of three levels, then measures it with gzip. It calls the result *apparent complexity* ([§2.1](https://arxiv.org/html/1405.6903v1#S2.SS1)), a kind of resource-bounded sophistication. That is the kind worth measuring: plain sophistication, as we'll see at the end, stays tiny on a cup like ours.

We draw the picture the same way, with two changes, so that every bit can be counted:

- **Blocks instead of a blur.** We cut the grid into blocks of $(GRAIN) × $(GRAIN) cells (*macrocells*, so to speak), count the cream in each, and round the count to coffee, mixed or cream for that block.
- **Our own code instead of gzip.** We predict the picture one block at a time, as [notebook 03](https://zxygentoo.github.io/the-ninety-percent-list/03.A.Tutorial.Introduction.to.the.Minimum.Description.Length.Principle.html) predicted bits: from counts of the levels seen so far, with ½ added to each count so that no level is ever ruled out. A level predicted with chance ``p`` costs ``-\log_2 p`` bits, and the bits add up exactly, with no file headers or byte rounding.
"""

# ╔═╡ 4bd5c2db-9789-571e-b687-01d565e70f78
blocks(n) = [k:k+GRAIN-1 for k in 1:GRAIN:n]

# ╔═╡ cf451b06-86ff-5148-9e50-dc53254a999b
counts(grid) = [sum(@view grid[r, c]) for r in blocks(size(grid, 1)), c in blocks(size(grid, 2))]

# ╔═╡ 66351b38-9d72-5278-9004-727692434b75
level(k) = round(Int, k / GRAIN^2 * (LEVELS - 1))

# ╔═╡ c1d268f6-1227-54c8-b82c-e95c9e41b043
picture(grid) = level.(counts(grid))

# ╔═╡ eb6d7923-e9cc-5267-be17-9197b28bbc05
md"""
The three cups again, from across the room:
"""

# ╔═╡ bec82409-8c16-5f1a-a32f-1fa297473cad
md"""
Each picture is a macrostate: its ``S`` is every grid that looks the same from across the room. The picture's code length is the complexity. Picking out our grid among all of ``S`` takes ``\log_2 |S|`` bits, and that is the entropy.
"""

# ╔═╡ f09c41e9-fd0a-5d29-b8eb-4d08aeb201d9
md"""
## Measuring the cup

### The index
"""

# ╔═╡ 838da427-2e6c-53d5-bd62-dfbd36eda11d
WAYS = [
	Float64(log2(sum(
		binomial(big(GRAIN^2), k)
			for k in 0:GRAIN^2 if level(k) == ℓ
	)))
	for ℓ in 0:LEVELS-1
]

# ╔═╡ d06684f6-bd62-59b9-b103-680a2929725f
let cells = GRAIN^2, cream = filter(k -> level(k) == LEVELS - 1, 0:cells), mixed = filter(k -> level(k) == 1, 0:cells)
    coffees = cells - first(cream)
    Markdown.parse("""
    A block at a given level can be filled in many ways. Each of its $(cells) cells holds cream or coffee, so a block has ``2^{$(cells)}`` fillings in all.

    A cream block, with at most $(coffees) coffees, has ``\\binom{$(cells)}{0} + \\binom{$(cells)}{1} + \\dots + \\binom{$(cells)}{$(coffees)}`` fillings, about ``2^{$(round(Int, WAYS[end]))}``. A coffee block is the same, with the roles swapped.

    A mixed block, with $(first(mixed)) to $(last(mixed)) creams, gets the rest: $(round(100 * sum(binomial.(cells, mixed)) / 2^cells; digits = 1))% of all fillings. Most fillings are close to half and half, as most runs of coin flips are.

    Naming one filling among ``W`` takes ``\\log_2 W`` bits: about $(round(Int, WAYS[end])) for a cream or coffee block, and $(round(Int, WAYS[2])) for a mixed one.
    """)
end

# ╔═╡ 972d5f51-264b-5420-bd19-46afc1207e68
md"""
The index picks one filling per block, so it costs the sum of those bits over the picture:
"""

# ╔═╡ 2aec1c73-d8b6-5cf1-a8af-b2a98e99edcc
index_bits(grid) = sum(WAYS[picture(grid).+1])

# ╔═╡ 1ab97230-bd3b-4b2e-b14c-fcc379b5d0d3
md"The paper estimates the entropy with gzip; we count it exactly here."

# ╔═╡ aa7aeb34-8c99-5baf-990b-49b1c9cd37f6
md"""
### The model

To write the picture down, we read it row by row and predict each block's level from the block above and the block to its left, with separate counts for each pair of neighbours.

> Why those two? They're the nearest blocks already written, so whoever decodes the picture knows them too. And near blocks are the best clue, since the picture comes in patches: inside one, a block matches its neighbours. The guesses go wrong mostly at the edges between patches, so a plain picture costs little, and a ragged one costs a lot.
"""

# ╔═╡ 463dff7c-36c6-51b5-92da-afc00ad3c9e0
"""
    code_bits(picture, L)

The length of an adaptive code for a picture of symbols `0:L-1`, read row by row. Each symbol is predicted from its upper and left neighbours, with notebook 03's add-½ counts. A neighbour off the edge counts as an extra symbol, `L`.
"""
function code_bits(picture, L)
    tallies = Dict{Tuple{Int,Int},Vector{Int}}()
    bits = 0.0
    for i in axes(picture, 1), j in axes(picture, 2)
        context = (i == 1 ? L : picture[i-1, j], j == 1 ? L : picture[i, j-1])
        tally = get!(() -> zeros(Int, L), tallies, context)
        s = picture[i, j]
        bits -= log2((tally[s+1] + 1 / 2) / (sum(tally) + L / 2))
        tally[s+1] += 1
    end
    bits
end

# ╔═╡ 5bc07af6-db00-5134-94ac-a564520c5d71
model_bits(grid) = code_bits(picture(grid), LEVELS)

# ╔═╡ 1061c358-1f95-5d23-aef5-71916ad1ebb1
PARTS = (model = model_bits.(HISTORY), index = index_bits.(HISTORY));

# ╔═╡ 815f5c7b-6b54-54bf-8760-b77442e87cbb
md"""
For reference, we also run the same code on the fine grid, cell by cell. It is a one-part code for the cup, so it's an upper bound on ``K(x)``: the role gzip plays in the paper.
"""

# ╔═╡ f25b5baf-e24d-5af4-9b33-d69eddc4e899
FINE = code_bits.(HISTORY, 2);

# ╔═╡ 14c5faa4-1e98-5439-a9f7-351d8ba8eeef
md"""
### Two curves
"""

# ╔═╡ e7593359-46f3-4104-b384-95a6e0db02d5
md"""
We measure both parts at each of the $(length(TIMES)) snapshots: the index, our entropy, and the model, our complexity. Three of them get a closer look: the start, the end, and the moment the model costs the most, which is the middle cup in every figure so far.
"""


# ╔═╡ b99639d0-0262-5261-9d46-09eb93600ffc
SNAPSHOTS = [firstindex(TIMES), argmax(PARTS.model), lastindex(TIMES)]

# ╔═╡ 0ae15272-54c6-51bf-8c02-8a024419c8bd
md"""
## Measuring the ruler

We found the hump, but is it really in the cup, or in the ruler?

For the hump to mean interestingness, the ruler has to respond to the cup's structure, and to nothing else. So we test our ruler the way we'd test any instrument: change one thing at a time, and watch the reading.

A grid comes in two parts:
- how much cream each row holds,
- and how that cream is arranged within the row.

Rows, because the cup is the same all the way across: only depth matters. We take the two parts in turn, the arrangement first.

### The arrangement

To change the arrangement alone, we make *siblings* of the cup by shuffling every row. A sibling keeps the cream at each depth and loses every pattern within a row: it is a generic member of a different ``S``, "grids with these row counts", not "grids with this picture".
"""

# ╔═╡ 2545bc50-7435-5fb3-a7ba-988c29555731
sibling(grid, rng) = stack([shuffle(rng, row) for row in eachrow(grid)]; dims = 1)

# ╔═╡ 8c34cab4-1b30-593c-bfcd-b6e738e437ad
SIBLINGS = 20

# ╔═╡ fd370332-bdf0-4cf6-8166-37f1c837d614
md"And we need a control, with structure within each row that a shuffle destroys. We choose a cup whose cream line starts as a long wave across it:"

# ╔═╡ 6a31edf9-f251-5b85-b7ce-33c5446a7401
WAVY = cup(N; line = j -> N ÷ 2 + round(Int, 0.2N * sin(2π * j / N)));

# ╔═╡ 40696d72-dae6-5580-9bb2-0336dcedc4cb
EARLY = findall(<=(20_000_000), TIMES)

# ╔═╡ 7738aea1-2e34-44e6-9410-0fd852f3d230
WAVED = first(history(WAVY, TIMES[EARLY]));

# ╔═╡ e6fee69a-24a0-52b0-9b53-289dc60c9e4d
"At each moment: the cup's model bits, and the lowest, mean and highest over `SIBLINGS` of its siblings."
function against_siblings(grids; rng = Xoshiro(99))
    others = [[model_bits(sibling(grid, rng)) for _ in 1:SIBLINGS] for grid in grids]
    (own = model_bits.(grids), low = minimum.(others), mean = sum.(others) ./ SIBLINGS, high = maximum.(others))
end

# ╔═╡ 45657bac-da48-58f9-abe5-d0a25b492f65
BANDS = [
	"the cup" => against_siblings(HISTORY[EARLY]),
	"the wavy cup" => against_siblings(WAVED)
]

# ╔═╡ 669e9e7b-6806-5679-ac21-7a094ec942e9
md"""
Here are both cups over the first 20 million swaps, where the hump is, each against the range of its $(SIBLINGS) siblings:
"""

# ╔═╡ 098dc3c4-b1e8-5c27-8ce0-22ab68a0c53e
md"""
### The row counts

That leaves how much cream each row holds. Can it make a hump?

It turns out it can, through the rounding.

In a row half cream, a block holds about 12 creams and reads *mixed* almost every time. In a row three-quarters cream, it holds about 19, right on the line between mixed and cream, and lands on either side at random: it *flickers*. The same goes for a row a quarter cream, on the line between coffee and mixed.
"""

# ╔═╡ 2e42b110-cf6e-55dc-94c9-1df91e086e8d
"The chance of each level for a block whose rows hold, on average, a share `m` of cream. Its count of cream is binomial: $(GRAIN^2) coin flips, each cream with chance `m`."
level_odds(m) = [
	sum(
		binomial(GRAIN^2, k) * m^k * (1 - m)^(GRAIN^2 - k)
		for k in 0:GRAIN^2 if level(k) == ℓ
	)
	for ℓ in 0:LEVELS-1
]

# ╔═╡ f1352af5-44a3-56f2-9275-320f655c5522
md"""
And if we plot the entropy of a block's level by the share of cream in its rows, we can see the binomial at work, a bump at each threshold where the count of cream can land on either side:
"""

# ╔═╡ de3b72e1-8186-5701-bbef-022f12cd21fe
"The fewest bits a block's level costs, on average, when its rows hold a share `m` of cream: the entropy of its level."
block_bits(m) = -sum(p -> p > 0 ? p * log2(p) : 0.0, level_odds(m))

# ╔═╡ 1653e7b9-8155-56ff-b519-2c58f2d6fc28
md"""
As the cup mixes, every row slides from all cream or all coffee toward half. It starts off the bumps and ends in the dip between them, so on the way it has to cross one: the cream rows the bump at three-quarters, the coffee rows the one at a quarter. In the middle of the run, many rows are crossing at once.

To check, we need to know where the rows are at each moment, and a trick makes that easy. Swapping two cells that agree changes nothing, so we may as well swap every pair we pick, even two creams: they trade places, and the cup looks the same. Then each cream is a random walker, hopping to a random neighbour: left, right, up or down. (The rule is known as the *symmetric exclusion process*.)

Half the hops are sideways and keep a cream in its row; a quarter go up and a quarter down. So in a *turn*, about one hop per cream, a row keeps half its cream and gets a quarter of each neighbour's, on average. That's a blur: turn after turn, it softens the sharp edge between cream and coffee into an S-curve that flattens toward half. A metal bar, hot along one half and cold along the other, evens out the same way, by the [heat equation](https://en.wikipedia.org/wiki/Heat_equation).
"""

# ╔═╡ 8ad94f7a-8c04-534b-af2c-a1542dab0d47
md"""
Here is the cup at our three moments, its heat profile painted as a cup, and its rows (dots) against that profile (line), over the bumps (shaded):
"""

# ╔═╡ e2cf19ee-50b9-535e-99e3-0a676eb38f20
md"""
To put a number on the crossing, we read each block's cost off the bumps, at its rows' share in the heat profile, and add up the picture's blocks. The total is a *floor* under the picture's code: the fewest bits any code must pay, on average, for a sibling of the heat profile, whose cells are coin flips at their rows' shares.
"""

# ╔═╡ 7e2be8bb-66f6-5d53-a271-d3edee5a54db
"The floor under the code of a picture whose rows hold the cream `shares`: every block pays for its level's coin flip."
floor_bits(shares) =
	sum(
		length(blocks(N)) * block_bits(sum(shares[r]) / GRAIN)
		for r in blocks(N)
	)

# ╔═╡ ae4b5d84-ff2d-5179-99ef-6eeec62d8398
md"""
Here are the heat profile (top), its flicker (middle), and each column of flicker added up (bottom), over the whole run (left) and its first 8 million swaps (right).

And the floor itself has a hump.

> The hump rises fast. For a closer look at its start, we rerun the same mix up to 8 million swaps, snapshotted ten times as often, and show it on the right.
"""

# ╔═╡ 2bca3644-6e52-5cc3-92b3-cdd417fc33aa
md"""
The flicker starts as two thin bands at the cream's edge. They fan out toward the walls, then fade as the rows sink into the dip. Added up, they make the hump on their own: the heat profile, seen through the rounding. Our code pays more for most of the run: it learns the odds as it goes, and it can't tell one depth from another, which costs most mid-run, when the rows differ most. But the shape is the floor's.
"""

# ╔═╡ 4d7ea591-ff9f-57c4-91ae-d7b01508c90b
md"""
### The rounding

Let's turn one more dial: the ruler itself.

We keep the cup and change only how a block's count is rounded, to 2 or 5 levels instead of our 3, or not at all, and code each picture the same way:
"""

# ╔═╡ 5d9a9d50-72ec-5623-a789-a09bc3cf8e9d
"The code length of a grid's picture, with its blocks rounded to `L` levels instead of $(LEVELS)."
rounded_bits(grid, L) = code_bits(round.(Int, counts(grid) ./ GRAIN^2 .* (L - 1)), L)

# ╔═╡ 697920c7-79e7-556d-90e0-cc0ea93ff529
RULERS = [
	"2 levels" => rounded_bits.(HISTORY, 2),
	"3 levels, ours" => PARTS.model,
	"5 levels" => rounded_bits.(HISTORY, 5),
	"no rounding" => code_bits.(counts.(HISTORY), GRAIN^2 + 1),
];

# ╔═╡ 680c73b1-fa61-5f98-a966-5fc25d2868c1
md"""
Only our 3 levels bring the curve back down. With 2, the one threshold sits at half, right where the mixed cup ends up, so its blocks flicker to the end. With 5, the thresholds sit close enough to half that the end still flickers. And with no rounding at all, the code climbs and stays, like entropy. Whether the curve falls is the ruler's choice: it falls only if the mixed cup ends up far from every threshold.
"""

# ╔═╡ fe775ab5-bc68-52f2-806d-e5ed6ba3e718
md"""
The cup has a say too. A cup three-quarters cream ends up right on a threshold, and even with our 3 levels, its curve never comes back down. Here are both cups' pictures at the end, and their codes over time:
"""

# ╔═╡ 0a499c23-e582-5289-87d8-8c8a2cc94ff2
THREE_QUARTERS = let grids = first(history(cup(N; line = _ -> 3N ÷ 4), TIMES))
    (final = last(grids), model = model_bits.(grids))
end;

# ╔═╡ 0d62907f-d337-5306-b425-8a9e4da0a7a8
md"""
### The verdict

So our ruler reads the row counts through its thresholds, and barely sees the arrangement. Its hump is no sign of structure in the cup: the heat equation, which knows only the cup's size and the time, draws it through the thresholds, and both its rise and its fall are set by where they sit. Nor is the cup's likeness to its siblings a sign of no structure, since the ruler missed a wave we could see. This ruler can't tell either way.

Our own first principle says what went wrong. The flicker is randomness, coin flips no model could predict, so it belongs in the index. A fixed picture can't put it there: it writes every flicker into the picture, and bills it to the model.

> The paper met the same artifact ([§6](https://arxiv.org/html/1405.6903v1#S6)) in a second cup, whose cream particles walk independently and, as the paper shows analytically, stay simple. The 3-level ruler drew a hump there too. The paper blamed flickering rows and adjusted the ruler, snapping cells near their row's majority to it: in effect, pulling the flicker back out of the picture. That erased the second cup's hump but kept ours, so the paper suggested ours may be real. Yet independent walkers spread by the same heat equation as our swaps, so both cups' rows flicker alike. Why the adjusted ruler kept our cup's hump, the paper doesn't say, and we haven't run it. For our ruler at least, the hump is the same artifact.
"""

# ╔═╡ 2c5d2159-8022-54bc-b02b-0b453802d8f8
md"""
## What the hump measures

Our hump measures the heat profile, seen through a rounding rule.

For this cup, theory settles what the measurement can't. A short program that flips coins almost always makes generic outputs: for ``S`` we can take every output about as likely as this one, a model of just ``O(\log n + \log t)`` bits. So plain sophistication stays tiny on the cup. Aaronson saw this coming and proposed bounding resources, in the hope that a half-mixed cup has no fast shortcut. A coarse picture is about as bounded as a model gets, and the hump it measured was its own.

Where, then, do the photo's tendrils come from? Not from diffusion, which smooths small patterns first: left alone, a cup mixes into its profile plus noise, as ours did. Carroll [suspected as much](https://scottaaronson.blog/?p=762#comment-28585). Of the picture on his slide, he wrote: "I reached in and poked it with a spoon." The tendrils are the spoon's, a flow that stretches and folds the cream faster than diffusion can smooth it. A spoon and coin flips still make a short program, so plain sophistication can't see the tendrils either; whether a bounded measure can is still open.

No simulation can settle that, and the paper ([§7](https://arxiv.org/html/1405.6903v1#S7)) ends there too: a compressor bounds ``K`` only from above, and showing that a state *is* complex takes a bound from below. What we can say is smaller and sharper: a measured hump is a claim about the cup and the ruler together, and the ruler's share has to be counted before the cup's.
"""

# ╔═╡ 1871fd91-a3da-56cc-b5b4-a5e589edebf4
md"""
## Appendix
"""

# ╔═╡ 844eda92-7978-5365-89ed-f6ec02ae4141
rowshare(grid) = vec(sum(grid; dims = 2)) ./ size(grid, 2)

# ╔═╡ 8d9fe6e8-2081-5e5c-bd44-140f4891fe52
"""
The expected share of cream in each row after `tries` tries of `mix!`.

A try picks two cells, so ``n^2/2`` tries make a turn; the tries `mix!` skips count too, since by the trick they are hops. Each turn, a row keeps half its cream and gets a quarter of each neighbour's; at a wall, a row stands in for its missing neighbour.
"""
heat(tries) = foldl(1:round(Int, tries / (N^2 / 2)); init = rowshare(cup(N))) do m, _
    p = [m[1]; m; m[end]]
    @. p[2:end-1] / 2 + (p[1:end-2] + p[3:end]) / 4
end

# ╔═╡ b29d08d4-dede-5760-bc09-01f41d573787
PROFILE = heat.(TRIED);

# ╔═╡ fadf156b-fb9e-5c66-bf70-97d6dfc9eb25
FLOOR = floor_bits.(PROFILE);

# ╔═╡ 13e4ca95-8219-5958-b4b7-b58d59c0d604
ZOOM = let times = 0:50_000:8_000_000
    grids, tried = history(cup(N), times)
    profile = heat.(tried)
    (; times, profile, model = model_bits.(grids), floor = floor_bits.(profile))
end;

# ╔═╡ 913b2bbd-bb43-532e-9cf6-59af771520ce
commas(x) = replace(string(round(Int, x)), r"(?<=\d)(?=(\d{3})+$)" => ",")

# ╔═╡ 21b7a84e-d406-59b8-b58f-11ae99d10ddb
let rows = map(SNAPSHOTS) do k
        model, index = PARTS.model[k], PARTS.index[k]
        "| $(commas(TIMES[k])) | $(commas(model)) | $(commas(index)) | $(commas(model + index)) | $(commas(FINE[k])) |"
    end
    Markdown.parse("""
    | swaps | model | index | two-part total | the fine grid, cell by cell |
    |--:|--:|--:|--:|--:|
    $(join(rows, "\n"))
    """)
end

# ╔═╡ 9755c075-0984-5c72-93fd-852c38450029
let peak = argmax(PARTS.model), cream = filter(k -> level(k) == LEVELS - 1, 0:GRAIN^2)
    gap = abs(PARTS.model[end] + PARTS.index[end] - FINE[end])
    beat = FINE[peak] - PARTS.model[peak] - PARTS.index[peak]
    Markdown.parse("""
    The index climbs and levels off, as entropy should. The model climbs from $(commas(PARTS.model[1])) bits to $(commas(PARTS.model[peak])) at $(commas(TIMES[peak])) swaps, then falls back to $(commas(PARTS.model[end])). Those are Carroll's two curves.

    Something is off at the start, though. The index charges $(commas(PARTS.index[1])) bits for a cup the fine code writes in $(commas(FINE[1])). A cream block may hold anywhere from $(first(cream)) to $(last(cream)) creams, in any arrangement, and our cup is the one grid where every block is full. The fine code names it far more cheaply than the two parts do, so the cup begins as a very special member of its macrostate, not a generic one.

    In between, the two parts even beat the fine code, by $(commas(beat)) bits at the peak. The fine code doesn't know that the cream thins toward the bottom, and the picture does, so there it is too loose a bound to tell how generic the cup is.

    By the end, the two-part total and the fine code agree to within $(commas(gap)) bits. The fine code can't name the mixed cup any more cheaply: it is a generic member, with nothing to it beyond its picture.
    """)
end

# ╔═╡ 0b2cb819-7724-5e46-9daa-728c25c3aadf
let (_, ours) = BANDS[1], (_, wave) = BANDS[2], peak = argmax(ours.own)
    outside = count(@. ours.own < ours.low || ours.own > ours.high)
    Markdown.parse("""
    Shuffling the rows barely moves the reading. At the peak the cup costs $(commas(ours.own[peak])) bits, and its siblings $(commas(ours.mean[peak])) on average. The cup strays outside their range at $(outside) of $(length(ours.own)) moments. Among $(SIBLINGS + 1) cups alike, any one is the lowest or the highest 2 times in $(SIBLINGS + 1), so chance alone would give about $(round(Int, 2 * length(ours.own) / (SIBLINGS + 1))).

    The control adds a caveat: this ruler hardly sees arrangement at all. The wavy cup stands out only at the start, while its edge is clean. Soon after, it measures like its siblings, though its wave is still plain to see.

    The hump is not in the arrangement.
    """)
end

# ╔═╡ 25fa19f2-8383-513e-a786-c48c341b7369
md"""
The dots follow the line, and the rows are where we expected: none on a bump at the start, most of them at $(commas(TIMES[SNAPSHOTS[2]])) swaps, and none at the end, when every row has crossed into the dip.
"""

# ╔═╡ 9330f822-251a-5255-90d1-27109fe4d060
COFFEE, CREAM = colorant"#4a2c1d", colorant"#f1e3c6"

# ╔═╡ 6d2dafab-9bd2-5707-8508-dcf3c4569b12
"Draw a grid in the cup's colours, from coffee (0) to cream (`top`), with row 1 at the top."
function draw_cup!(ax, grid; top = 1)
    ax.aspect = DataAspect()
    heatmap!(ax, rotr90(grid); colorrange = (0, top), colormap = cgrad([COFFEE, CREAM]))
    hidedecorations!(ax)
    hidespines!(ax)
    ax
end

# ╔═╡ d079379c-7ba6-5831-9407-f81a59332387
VIZ = (surface = "#fcfcfb", text = "#0b0b0b", text2 = "#52514e", grid = "#e4e3de")

# ╔═╡ 72b26594-2349-54d0-9878-15f1e66c9ab9
THEME = Theme(
    fontsize = 13, backgroundcolor = VIZ.surface, textcolor = VIZ.text,
    Axis = (backgroundcolor = VIZ.surface, xgridcolor = VIZ.grid, ygridcolor = VIZ.grid,
            topspinevisible = false, rightspinevisible = false, leftspinecolor = VIZ.text2, bottomspinecolor = VIZ.text2,
            xtickcolor = VIZ.text2, ytickcolor = VIZ.text2, xticklabelcolor = VIZ.text2, yticklabelcolor = VIZ.text2,
            titlealign = :left, titlefont = :regular, titlesize = 14),
    Legend = (framevisible = false, backgroundcolor = VIZ.surface),
);

# ╔═╡ aac13d7d-f036-5545-b4bd-e6d7f576e6ee
with_theme(THEME) do
    fig = Figure(size = (760, 290))
    for (col, k) in enumerate(SNAPSHOTS)
        draw_cup!(Axis(fig[1, col]; title = "$(commas(TIMES[k])) swaps"), HISTORY[k])
    end
    fig
end

# ╔═╡ b6d3cb98-7333-5c4f-986e-9d00e24a5ff4
with_theme(THEME) do
    fig = Figure(size = (760, 290))
    for (col, k) in enumerate(SNAPSHOTS)
        draw_cup!(Axis(fig[1, col]; title = "$(commas(TIMES[k])) swaps"), picture(HISTORY[k]); top = LEVELS - 1)
    end
    fig
end

# ╔═╡ b42ac46c-1ff5-58c6-b8c1-dc89b453fbc4
with_theme(THEME) do
    fig = Figure(size = (760, 520))
    grids = ["the wavy cup" => WAVY, "one of its siblings" => sibling(WAVY, Xoshiro(1)), "$(commas(TIMES[EARLY[2]])) swaps later" => WAVED[2]]
    for (col, (name, grid)) in enumerate(grids)
        draw_cup!(Axis(fig[1, col]; title = name), grid)
        draw_cup!(Axis(fig[2, col]), picture(grid); top = LEVELS - 1)
    end
    Label(fig[1, 0], "the cup"; rotation = π / 2, tellheight = false)
    Label(fig[2, 0], "its coarse picture"; rotation = π / 2, tellheight = false)
    fig
end

# ╔═╡ 94ddea7e-f5c8-5a85-bfa8-3ef3c07f70fb
INDEX_COLOR, MODEL_COLOR, SIBLING_COLOR = "#2a78d6", "#eb6834", VIZ.text2

# ╔═╡ 739f977d-424e-5bb8-a820-1dfed42c534c
with_theme(THEME) do
    fig = Figure(size = (760, 1000))
    for (col, k) in enumerate(SNAPSHOTS)
        draw_cup!(Axis(fig[1, col]; title = "$(commas(TIMES[k])) swaps"), HISTORY[k])
        draw_cup!(Axis(fig[2, col]), picture(HISTORY[k]); top = LEVELS - 1)
    end
    Label(fig[1, 1, Left()], "the cup"; rotation = π / 2, padding = (0, 12, 0, 0))
    Label(fig[2, 1, Left()], "its coarse picture"; rotation = π / 2, padding = (0, 12, 0, 0))
    x = TIMES ./ 1e6
    upper = Axis(fig[3, 1:3]; ylabel = "bits", title = "the index, log₂|S|: the entropy")
    lines!(upper, x, FINE; color = VIZ.text2, linestyle = :dash, label = "the fine grid, coded cell by cell")
    lines!(upper, x, PARTS.index; color = INDEX_COLOR, linewidth = 2, label = "the index")
    scatter!(upper, x[SNAPSHOTS], PARTS.index[SNAPSHOTS]; color = INDEX_COLOR)
    axislegend(upper; position = :rb)
    lower = Axis(fig[4, 1:3]; xlabel = "swaps (millions)", ylabel = "bits", title = "the model, the coarse picture's code: the complexity")
    lines!(lower, x, PARTS.model; color = MODEL_COLOR, linewidth = 2)
    scatter!(lower, x[SNAPSHOTS], PARTS.model[SNAPSHOTS]; color = MODEL_COLOR)
    linkxaxes!(upper, lower)
    hidexdecorations!(upper; grid = false)
    foreach(row -> rowsize!(fig.layout, row, Aspect(1, 1)), 1:2)
    fig
end

# ╔═╡ 81655b0e-8ed5-51c4-9cf6-f960a7ff1d60
with_theme(THEME) do
    fig = Figure(size = (760, 300))
    x = TIMES[EARLY] ./ 1e6
    axes = map(enumerate(BANDS)) do (col, (name, b))
        ax = Axis(fig[1, col]; title = name, xlabel = "swaps (millions)", ylabel = col == 1 ? "bits" : "")
        band!(ax, x, b.low, b.high; color = (SIBLING_COLOR, 0.25), label = "its $SIBLINGS siblings")
        lines!(ax, x, b.mean; color = SIBLING_COLOR, linestyle = :dash, label = "their mean")
        lines!(ax, x, b.own; color = MODEL_COLOR, linewidth = 2, label = "the cup")
        ax
    end
    axislegend(last(axes); position = :rt)
    linkyaxes!(axes...)
    fig
end

# ╔═╡ 5d643d91-c823-5432-8757-06e4edb95539
with_theme(THEME) do
    fig = Figure(size = (760, 230))
    ax = Axis(fig[1, 1]; xlabel = "share of cream in the block's rows", ylabel = "bits per block",
              xticks = ([0, 1/4, 1/2, 3/4, 1], ["0", "¼", "½", "¾", "1"]))
    m = range(0, 1; length = 401)
    band!(ax, m, 0, block_bits.(m); color = (MODEL_COLOR, 0.3))
    lines!(ax, m, block_bits.(m); color = MODEL_COLOR, linewidth = 2)
    text!(ax, [1/4, 3/4], [1.04, 1.04]; text = ["coffee or mixed?", "mixed or cream?"], align = (:center, :bottom), color = VIZ.text2)
    text!(ax, [0.01, 1/2, 0.99], [0.03, 0.15, 0.03]; text = ["coffee", "mixed", "cream"], align = [(:left, :bottom), (:center, :bottom), (:right, :bottom)], color = VIZ.text2)
    xlims!(ax, 0, 1)
    ylims!(ax, 0, 1.3)
    fig
end

# ╔═╡ 3c3bebee-e019-5997-8433-9be0a3516dde
with_theme(THEME) do
    fig = Figure(size = (760, 800))
    m = range(0, 1; length = 401)
    for (col, k) in enumerate(SNAPSHOTS)
        draw_cup!(Axis(fig[1, col]; title = "$(commas(TIMES[k])) swaps"), HISTORY[k])
        draw_cup!(Axis(fig[2, col]), repeat(PROFILE[k], 1, N))
        ax = Axis(fig[3, col]; aspect = 1, yreversed = true, xlabel = "share of cream", ylabel = col == 1 ? "row" : "",
                  xticks = ([0, 1/4, 1/2, 3/4, 1], ["0", "¼", "½", "¾", "1"]))
        heatmap!(ax, m, [0.5, N + 0.5], reshape(block_bits.(m), :, 1); colormap = [(MODEL_COLOR, 0), (MODEL_COLOR, 0.3)], colorrange = (0, 1))
        scatter!(ax, rowshare(HISTORY[k]), 1:N; color = (VIZ.text2, 0.6), markersize = 4)
        lines!(ax, PROFILE[k], 1:N; color = VIZ.text, linewidth = 1.5)
        xlims!(ax, -0.04, 1.04)
        col > 1 && hideydecorations!(ax; grid = false)
    end
    Label(fig[1, 1, Left()], "the cup"; rotation = π / 2, padding = (0, 12, 0, 0))
    Label(fig[2, 1, Left()], "its heat profile"; rotation = π / 2, padding = (0, 12, 0, 0))
    fig
end

# ╔═╡ c7831b93-8a60-5145-bd3e-0ac6a0d585c0
with_theme(THEME) do
    fig = Figure(size = (760, 600))
    whole = (times = TIMES, profile = PROFILE, model = PARTS.model, floor = FLOOR)
    columns = ["the whole run" => whole, "the first $(commas(last(ZOOM.times))) swaps" => ZOOM]
    flicker_colors = [(MODEL_COLOR, 0), (MODEL_COLOR, 0.85)]
    bits = map(enumerate(columns)) do (col, (name, run))
        x, shares = run.times ./ 1e6, stack(run.profile)'
        profile = Axis(fig[1, col]; title = name, ylabel = "row", yreversed = true)
        heatmap!(profile, x, 1:N, shares; colormap = [COFFEE, CREAM], colorrange = (0, 1))
        flicker = Axis(fig[2, col]; ylabel = "row", yreversed = true)
        heatmap!(flicker, x, 1:N, block_bits.(shares); colormap = flicker_colors, colorrange = (0, 1))
        total = Axis(fig[3, col]; xlabel = "swaps (millions)", ylabel = col == 1 ? "bits" : "")
        col == 1 && vspan!(total, 0, last(ZOOM.times) / 1e6; color = (VIZ.text2, 0.08))
        lines!(total, x, run.model; color = MODEL_COLOR, linewidth = 2, label = "the picture, coded")
        lines!(total, x, run.floor; color = VIZ.text2, linestyle = :dash, label = "the floor")
        col == 1 && axislegend(total; position = :rt)
        linkxaxes!(profile, flicker, total)
        xlims!(total, extrema(x)...)
        hidexdecorations!(profile; grid = false)
        hidexdecorations!(flicker; grid = false)
        col == 2 && foreach(ax -> hideydecorations!(ax; grid = false), (profile, flicker))
        total
    end
    linkyaxes!(bits...)
    Colorbar(fig[1, 3]; colormap = [COFFEE, CREAM], limits = (0, 1), width = 8, label = "share of cream",
             ticks = ([0, 1/4, 1/2, 3/4, 1], ["0", "¼", "½", "¾", "1"]))
    Colorbar(fig[2, 3]; colormap = flicker_colors, limits = (0, 1), width = 8, label = "bits per block")
    fig
end

# ╔═╡ 095f88e4-d95f-5f63-b9f5-8093e7da6967
with_theme(THEME) do
    fig = Figure(size = (760, 320))
    ax = Axis(fig[1, 1]; xlabel = "swaps (millions)", ylabel = "bits (log scale)", yscale = log10,
              title = "the cup's picture, coded, by how its blocks are rounded")
    for ((name, bits), style) in zip(RULERS, [:dash, :solid, :dot, :dashdot])
        ours = name == "3 levels, ours"
        lines!(ax, TIMES ./ 1e6, bits; label = name, linestyle = style,
               color = ours ? MODEL_COLOR : VIZ.text2, linewidth = ours ? 2 : 1.5)
    end
    Legend(fig[1, 2], ax)
    fig
end

# ╔═╡ 10ffce3e-b291-56a9-9a95-96991783df4b
with_theme(THEME) do
    fig = Figure(size = (760, 280))
    draw_cup!(Axis(fig[1, 1]; title = "half cream"), picture(last(HISTORY)); top = LEVELS - 1)
    draw_cup!(Axis(fig[1, 2]; title = "three-quarters cream"), picture(THREE_QUARTERS.final); top = LEVELS - 1)
    ax = Axis(fig[1, 3]; xlabel = "swaps (millions)", ylabel = "bits", title = "the picture, coded")
    lines!(ax, TIMES ./ 1e6, PARTS.model; color = MODEL_COLOR, linewidth = 2, label = "half cream")
    lines!(ax, TIMES ./ 1e6, THREE_QUARTERS.model; color = VIZ.text2, linewidth = 2, label = "three-quarters cream")
    axislegend(ax; position = :rc)
    colsize!(fig.layout, 3, Relative(0.45))
    fig
end

# ╔═╡ fb11168a-67b1-5b02-abff-392ee7b434c7
OPENING = "data:image/jpeg;base64," * filter(!isspace, """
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
fU/k/wBP8Pr69uXQWifXldZTd25wTjLDPdHj1oz6svl7Rsc+ua67K+uK6Lque6KNOfG8cbauPWmm6oz5deVYOuRZOqWpbKl4u1Rp
zq2pU51H59775/8AR8IB6/IDKTAE0Agl6/x/q/P6PoOrHo+J9W91WSS2YtHbn0s99Pv8ksmvDz6YK50/P9ldTr57rptpthTOuymm
ynpmrNfRvFdN1PXFFN9GsVwlXvI4lliFYt2DbVji7J83oczWeaJ+/wAI0EhMEECZQmCGhJpEMjvglk0CExJxAAAQxMQMf0T557uX
6pKMmQCmJ2AAk1mwjKONRjKMsK7K82uuyvOq6ras2mi6jO6abqcappupzquE4QnFyysptl0zqmJRWbDnbeb0z4AD6fhABACaYAAB
He+o/KvqHz/b1tHP1efrulGXv8k78+jrzhCyJVXZXy6UqwzqEZw1K6rKc2rLbm8/ecY1yrPdGstOjPLRj0043QkiyVcrLJ1SzrTi
vyc+k4wWbLwXuPEfU+aDXq8w06AUAFCEP1PlvScO/wBD0Y9XwPsX2U2JO7Pb0x1q5R+l4pc/fzeXXFTOn5/sqhKvG4UW1WVVW06U
021dMU59FPTFVV1PTFFGmjeM9dtWsoT1maYR15NepOUZD5nT5W8YAfu8KGKmAACAhiYJqkpRRAR3xpW4yIjiOMoiYAAAIYBL23if
Yy/XZwmyAUNNACknHNjGUcajGUZa4ThnVddtebVVbVnVNF9GdU0aKMaopvozqqEoyoTh2V2S6HElgks2nmdHk9ceKTX0/CADQAME
AAEdT6p8m+q/P92/Vg6Pg9PQnnv+n4ZX5b+vOUJ1akIThz2khYwdZGm2nOsTtjx61Z55ePS2FkOuM+O3Hz6ZoQXHrKuFO86bs92s
ydazqcIPn0qlXYlPjfXeS+p84A9PmAAQUACTQ/Qee7nHt9F04tX577em2izMtnTZvPVlTf8AT8K5vQ5vPpipup8PszxlDnuqq2nU
hTbVqU1W1dMZ6NGfpiFc6+mK8+jPvFFVteswYazNCHqy6tSU67KjzOlzOnLGJ+zxgCggaCARYxMAUomqBEnoU0qlGQoyQRaAaGAC
aE0yXqvK+kl+0zrskYnYNFMQiTWdRjKGaouMsIThnUK5wzaqras6ppupxqmm+jOqKL6M6phOEqcXEp12S6IuGdRiQlp4/X4vbn5J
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
9XIvyT09V0eP1bDm9Dl3PFqspua42VlalGwQlE1ZJDhAWjjIFJyShZXLG6q1vRpuOWvVes8X7Lz9FFR59JOuSMiVIriWRiEogAId
FtJo149fm9E5Qnz3frx7dSdd1PTGPNpy8etVc4TVVF9KU03ValNF9O8UVXU7zVTdTvFNdlesxJLWYyHZKcLLEwSXp/M986JWs6ul
QJoKZLdKhlpBJYq0WKsLFBE4xYxFexGSJjVRYRGhKalUJKIyGRUwhJg5QZd859XyOvLxdXXxZ74utg6HfnoqufTHK5Pe49mOvTCM
0NNZQroXNaauUNkCYVuapDIVkbprMb4Nw9NwvbcunM9P16ODqSrnz04ykRclSEA4hNRikypFqqitvjPVZOvL5ng9T5ftMqvN57vV
4/Sq/n9HDc+ep057muFsYzuUbYxmrEpIjImkCcViyQpJy2U6IzVM9NJ6nJ3uzy3h9JydvHV8YHLpbKmRYRRKNcashWi0oiXlQluD
Rz9Z6G3l9/l1zW1W+b0T34d+pdTbXvGLNryce1Nd1ebRRpqrNTpo1M9WineM9OinWaKdNW85I3Q3iEbI3MJN2K2u6xTlsMvc24dZ
3FUs7tKnFpAslKplroRdGtE1VGy9UQNDzheZxPbOqWN2JCsBCUGTVcSQnKNSIqSBMgBVh63M5vbhl8z6Xn2+Z2b+zp559DL1zi5P
oObjpyqujRm44ao3OaGmOpmjor1mtWlVlrkpV7M5oulx3dbu415Hr39HG9PusfcvPreSnn1jdPEeX1bVhRtWGNbo4om6OCCdCGBG
9YYm5c+NdA5vZ3zt+f8AquN34+Y5/eq59cXV6uftirD1M+p5nN0MubljpjLnV8SmN0dSl2FVSm4rV8Sp2SKS3SZY+p52VnX0ezzZ
+my+X1zw7ubPh36Jzoc+nUOTGzqw5kTqLkws7EeMjsLjldZcoOndw+xcnr+fX15cuzz+Lz+j2nW8H2cb9RVy5zV+anLw7bI4TN1Z
6qS+uiurqKqNYuqpr3m+murWXXCG8zVMdZvK9lznuou1nq+o4nf1nZ5vdy7Nbxrn12vnxTonNidRctWdM5ka6j5JHTjzUdJc5m9Y
UbjAJ9LcJcerISWTUrloVAnDEK0MTiDGCkgxczp4rnn2ydk7+dp1KatK7c6uXt5ZDLtqxrn19aUvDp9JI8tX7F15CfriPLWemkec
v78rOVt0iQ0Z77PQToqOpz89UtO7gep7cs9PPo8nr6seTE6seWrOjHnRs6K5wdCOFWdB80Oiuaq6fofGevSvz/p+MnIsdB1Y4r95
15tOHpjFzOtRjfFh1Hm8Or0DrzcPUyPJS9Wzy0/UM81o7wnL07bAvs2WZOrh12ei3ZrdZ5Pmuzxc67HI7Pjs66cOcufXfXjE1xzF
aY0IvWdJpeVGqGZVq6vnuzHs/G+58nrHBssrNWzm311IRr3I8Tr5s3jR6efnvHDa45lfZa8OPoCzzy9JI80/TlnmJenlZwNXZ32e
f29us0+o5nd6c7/Ae3+d51zutyexXEhSuXW1VslEBAIiQRBkZJEnCJcqQtKQ+pqEvN3SaqUoOwjNLAk4TkiMZ1jkAKEZbCBZXzNn
A7cNkvFbN59Dr4PYXWoms0cvpcsdVtcpJSgmpSzkpiLJy1u2VVF8konovszXaLzTj6z1PJ6u9r3jyfqeLZrPh6s64ei9VssVYWKu
JcqI2aTJE2GIs2mKJr+k/LfYR6DyPV8LvHXr5Vh39fG6hvy7MtZ89+XOsxEibhKJCBuMiTTWQpWFkJpq25tm5XoovT1FO3ZZ4XL7
bzFmv5x6vyeOkknz2MBpNYwsgicY1Yqo2XlCLvT+Q7EfTfK9rxG8W5uWjodDhds7EZlZc2jLm5KLqJQbGMlBgMaDUqGnZb0MHT1m
1Tpl9X2+D6Lpz43hfrXg8bx8zr+PM84S5dWANpK0ACSNRQ0AgLBxRIiH2Eznl9F6prXQqGXxqRcooabIDJa69EzG98znS6CThcj2
2fty8pkrq68rexyfUalK307zyOb1uJm34rMGb0Jcymu3LiSO3Lguz0D4Fh3Hx77OmsN5q2VW2b9vJ6W8vm+o4HLfSj4X3fTGlLxi
4aeb0PH6yFVeo4FVjhGNk1XOyEdFpjfRul5M+1OOJ1r+4can2/zneHXbqS7qvr6mHH1+bZys5TNZZ4YJ01zUdSXGR3DiM7k+HZXc
lxZydW3l9JdjmWU7+dtNXJ9h42X023yHoenPicXFDzenZXUY1KEY6kYzjUYSEhG11QtdiYrNVq5NV2iNO72/kunPy+S+8w+gzdux
1dBVwsvT5hhz24I1SwB0ZcpHWfJZ1nyJnVfNmb3g1HT6GC4txxUvpejk6nTn5aclm7fJem8Fz69GtU89zjGNk4wKcRCQrEpsg5TK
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
5E8mMYxjGMYyQ8n5l5F8X/T5NQ5UzlTOVM5UzlTOVM5UzlTOVM5UzlTOVM5UzlTOVUOVM5VQ5VQwsZRozQ+rF1oZPrUK/QeTzXR+
5LtPoiUylCUqfKmcqZypnKmcuZypnKmcqZypnKmcqZypnKmcqZypmBi1SxS9C600adqSsqfQqyd5yJsnut1Kcj7EdJa7OpK79hDF
5KZKEmcqZypnKmcuZy5nKmcuZypnKmcqZy5nLmcuZy5lKE1VRLrHJEBZSJjGMYx5SGMYxjH5l5F8XLkcuRokaJHLkcuZy5nLkcuR
y5nLmcuZy5nLmcuZy5nKkcuZy5nh0eGR4ZHhkeGieGieGR4ZHhkeGR4ZHhkeFR4VHhUeGR4ZHhkeGRi6PLpSiS6vLD5fdQr9B+R5
P3J9M4FFHCaGrD+GR4VHhUeFR4VHhUeFR4VHhUeFR4VHhUeFQ8MjwqK9NUjFx2tvh0LrDrTdolbrMkNlWR6dL6iG/bQxZ/VFb4Sg
pYbwyPDI8MjwyPDI8MjwyPDI8Mjwp4VHhUeFR4ZHhiHSZEQinnIkPJjyeTGMeTH7eGWqXhTwx4Y8MeGPDHhkeGPDHhzw54Y8Mjwy
PDnhzw54c8PnYt/0OI/BJbTHlhs6hW6D/wClLpnTW1FHCNsIXL53L+zxAxOVDoYd3KfRds1tUJlRjZ9P3kMWb6YdGDVsL7zKfSQh
ZQzkTGMYx5MYxkhjHk/Ks/vAfN7FvcsW8ls7FvLYsWLGNX+PNemfR9TCiPqfSr0fWX/Sl0zh20Ftw38P38b8eJJ7Sosb3w79VJ3E
yfbW61HvIsPpIZFXGvYXkYs2tsKiirUSxYsWLFixYtlYsWygPohdSBHKRMeTJDzYxjGMftfeA77ly5cuXLly/t3Lly5fK/u4tXw9
RbPpLr0eHfqR9T6VekiX/SllYRZKOEW+GhooFixYsWLFixYsaTSaTSYyF6OLMWv3KEt9ZQKT2RKRXdySJbH1Jjyjsnlb2UMR9Ikc
OhqrLZZXLly5cuXLl/LDrHo1bJEBZSJksmSGPKQxjGMY/YQuuBiWLFi3s3L53ztnYt79VXp4iNpTRU7pFDviLtn0qEiX/Rj1mIqR
VqUPVFGAheUV6fJb26i1RxsLOVuYrKvdaqVnOn0hL0zKlrVHv1U352/ZiTyfSG4zg6/fz39q5cuQ7ovfqkIh1jlImPJkhjGMYxjG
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
kanMjNBrXQiibBclYL4jvaPRYjlWkV0fHYKjHZKrJTJe/KWIxaN8ESdTchUnbVPMmXqrC0sXMfhU9fPuKh4/fuelX5l0lMnzp9s5
O3rVTL82kTFc7jU3ezE7DPNSukwqdj3Ezed3O/eXSU6eadyrVS72k/UugbvdqSt9S9xYUi9ypU7HSU6Ydz0m8ukXezlqTe7a7h3J
SJ/d7lQUXHSUqfKncvGp2K6R+9nLV+rtvFO5KdP7n7dyoLhpX7gmjt7SmNS46R+OgXHMTtKb3cnSU+ZO5nYaX9Gls7Q3HTUmOgdm
J2lu93J0lN3uZ+GlTdXuVgulpOGgfmJ2lmPclOnyJ9+5n7ulo8FFqh3EwdhpX8NA/MTtNHx7kpfyv37mpN3S0VeV3EwfhpX8NA/D
MTsqZlHh3Iv5S9zUmGlod7tENKzAfhpXYaB+Aladpo93uRvmx3cz9LRL83Y4NIqRry14aVuA7DSrhoHYCVp2VMxu73JQ/q+3cqjt
LR7yVxzU0kK8hJbSGlTAdpeGgdgJWnaeCCdx9Hx/buVTimlbiIRrhWmfBpaqka/KuJEs0nAXHS8NAu6JWnaXCdx9GX+4ncqnHTJV
DNTOgRrhXFSObOqeh46VM5al3BO2P7k6P+a379yqJvaZKodgSqHYFEx0rdAu722kx7kol8Hp9+5m46ZmGbDSeaaBdEg4bjpW6Dh2
1+93Ii+fczMdM3Abhp1SqGbBJlujQdiN0rcdBw7a7HuVq+LU7lZpm4DV8hKrNJHNhoYZqDsRulbj3KovclCv9tv27lbpmiVqW6Na
lUtIaKOag/EbpW45ydwL3J0f8tO41qTDTJVkFq1otcF0NtUVLKorVHRILpkxzk7cq+VS9ydH3O417BxEEck0IxIKtakBYTMnyz8N
BDRJ5Ci6VM5O3P3V7mZRZXWbs7jUtUytMuNcSJBwkBbaoiOTOQjnWJpFXyI9kTt1Ju9zNVqwVFIO6yeZF7HoJClS3xHJlpZ5lnar
yF5CyKljR1paunVPMh51uLCBMgYiCZqC4VxSRFLFIaGyuA7Ahp0zU7dSYdzRFFjdEtiiSVBLVjttHPRcnKWK5K2CQpFGJ5W+aio7
I5HWbRtTekZT6BuTGy2ZR/hRykjYsiC0S8xU9m5fOJax5H2dJDxLjkLGuUkpdUk4uuLilxS6dVDYXvQvlr1EtU49kdVHZmJaLAiR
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
""");

# ╔═╡ 614433d6-992e-5ce2-8a16-735acdbcd9e8
HTML("""<img src="$OPENING" alt="Three glasses of coffee: cream floating on top, cream swirling in, and fully mixed" style="display: block; width: 100%; border-radius: 4px;">""")

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CairoMakie = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[compat]
CairoMakie = "~0.15.16"
PlutoUI = "~0.7.83"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.13.3"
manifest_format = "2.1"
project_hash = "9c295f4c648f1532bebbd4bc31485dbcc9676b5d"

[[deps.AbstractFFTs]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "d92ad398961a3ed262d8bf04a1a2b8340f915fef"
registries = "General"
uuid = "621f4979-c628-5d54-868e-fcf4e3e8185c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "Test"]

    [deps.AbstractFFTs.extensions]
    AbstractFFTsChainRulesCoreExt = "ChainRulesCore"
    AbstractFFTsTestExt = "Test"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "e71ee7b4aa06b045259a7d6101e1cb45ad140bce"
registries = "General"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.1"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
registries = "General"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "7063ad1083578215c7c4bf410368150abe8d5524"
registries = "General"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.45"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Adapt]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "dee8388a9bec89c8713ad176f96960ae2f98598a"
registries = "General"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.7.4"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AdaptiveArrayPools]]
deps = ["Preferences", "Printf", "Random"]
git-tree-sha1 = "5feaa5055572e809b69b62f06826b1c1c8d3ebf3"
registries = "General"
uuid = "4f381ef7-9af0-4cbe-99d4-cf36d7b0f233"
version = "0.3.11"

    [deps.AdaptiveArrayPools.extensions]
    AdaptiveArrayPoolsCUDAExt = "CUDA"
    AdaptiveArrayPoolsMetalExt = "Metal"

    [deps.AdaptiveArrayPools.weakdeps]
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"

[[deps.AdaptivePredicates]]
git-tree-sha1 = "7e651ea8d262d2d74ce75fdf47c4d63c07dba7a6"
registries = "General"
uuid = "35492f91-a3bd-45ad-95db-fcad7dcfedb7"
version = "1.2.0"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
registries = "General"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.Animations]]
deps = ["Colors"]
git-tree-sha1 = "e092fa223bf66a3c41f9c022bd074d916dc303e7"
registries = "General"
uuid = "27a7e980-b3e6-11e9-2bcd-0b925532e340"
version = "0.4.2"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Automa]]
deps = ["PrecompileTools", "TranscodingStreams"]
git-tree-sha1 = "94eab0b3ccdcac361188cc661daf69d4433c1818"
registries = "General"
uuid = "67c07d97-cdcb-5c2c-af73-a7f9c32a568b"
version = "1.2.0"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "01b8ccb13d68535d73d2b0c23e39bd23155fb712"
registries = "General"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.1.0"

[[deps.AxisArrays]]
deps = ["Dates", "IntervalSets", "IterTools", "RangeArrays"]
git-tree-sha1 = "4126b08903b777c88edf1754288144a0492c05ad"
registries = "General"
uuid = "39de3d68-74b9-583c-8d2d-e117c070f3a9"
version = "0.4.8"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.BaseDirs]]
git-tree-sha1 = "8c290a1b223deaeea9aea44b235d24546da8eb98"
registries = "General"
uuid = "18cc8868-cbac-4acf-b575-c8ff214dc66f"
version = "1.4.0"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
registries = "General"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.CEnum]]
git-tree-sha1 = "389ad5c84de1ae7cf0e28e381131c98ea87d54fc"
registries = "General"
uuid = "fa961155-64e5-5f13-b03f-caf6b980ea82"
version = "0.5.0"

[[deps.CRC32c]]
uuid = "8bf52ea8-c179-5cab-976a-9e18b702a9bc"
version = "1.11.0"

[[deps.CRlibm]]
deps = ["CRlibm_jll"]
git-tree-sha1 = "66188d9d103b92b6cd705214242e27f5737a1e5e"
registries = "General"
uuid = "96374032-68de-5a5b-8d9e-752f78720389"
version = "1.0.2"

[[deps.CRlibm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e329286945d0cfc04456972ea732551869af1cfc"
registries = "General"
uuid = "4e9b3aee-d8a1-5a3d-ad8b-7d824db253f0"
version = "1.0.1+0"

[[deps.Cairo]]
deps = ["Cairo_jll", "Colors", "Glib_jll", "Graphics", "Libdl", "Pango_jll"]
git-tree-sha1 = "71aa551c5c33f1a4415867fe06b7844faadb0ae9"
registries = "General"
uuid = "159f3aea-2a34-519c-b102-8c37f9878175"
version = "1.1.1"

[[deps.CairoMakie]]
deps = ["CRC32c", "Cairo", "Cairo_jll", "Colors", "FileIO", "FreeType", "GeometryBasics", "LinearAlgebra", "Makie", "PrecompileTools"]
git-tree-sha1 = "90fc72982362b84546b64b44fa13e39a4ccb461e"
registries = "General"
uuid = "13f3f980-e62b-5c42-98c6-ff1f3baf88f0"
version = "0.15.16"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "0cfb779e24fdced77a05df1dbe99200821a9f563"
registries = "General"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.8+1"

[[deps.ChainRulesCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "2575de43dcab7c966651d86d7a42a75f477c53fa"
registries = "General"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.3"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CodecZstd]]
deps = ["TranscodingStreams", "Zstd_jll"]
git-tree-sha1 = "da54a6cd93c54950c15adf1d336cfd7d71f51a56"
registries = "General"
uuid = "6b39b394-51ab-5f42-8807-6242bab2b4c2"
version = "0.8.7"

[[deps.ColorBrewer]]
deps = ["Colors", "JSON"]
git-tree-sha1 = "07da79661b919001e6863b81fc572497daa58349"
registries = "General"
uuid = "a2cac450-b92f-5266-8821-25eda20663c8"
version = "0.4.2"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "b0fd3f56fa442f81e0a47815c92245acfaaa4e34"
registries = "General"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.31.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "a7cf827a79b378a381e31e5c7feca853ec19cb94"
registries = "General"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.4"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "8b3b6f87ce8f65a2b4f857528fd8d70086cd72b1"
registries = "General"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.11.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Reexport"]
git-tree-sha1 = "a633156e74096f90b3b5e833529292b651b5671a"
registries = "General"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.3"

[[deps.CommonSolve]]
deps = ["PrecompileTools"]
git-tree-sha1 = "6c389fa857f6ca5a95474b52a52023fd77f24cb7"
registries = "General"
uuid = "38540f10-b2f7-11e9-35d8-d573e4eb0ff2"
version = "0.2.14"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
registries = "General"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.5.5+2"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
registries = "General"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ComputePipeline]]
deps = ["Observables", "Preferences"]
git-tree-sha1 = "7bc84b769c1d384315e7b5c4ac03a6c303e6cf35"
registries = "General"
uuid = "95dc2771-c249-4cd0-9c9f-1f3b4330693c"
version = "0.1.8"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
registries = "General"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"
weakdeps = ["IntervalSets", "LinearAlgebra", "StaticArrays"]

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
registries = "General"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.CoreMath]]
deps = ["CoreMath_jll"]
git-tree-sha1 = "8c0480f92b1b1796239156a1b9b1bfb1b39499b4"
registries = "General"
uuid = "b7a15901-be09-4a0e-87d2-2e66b0e09b5a"
version = "0.1.0"

[[deps.CoreMath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a692a4c1dc59a4b8bc0b6403876eb3250fde2bc3"
registries = "General"
uuid = "a38c48d9-6df1-5ac9-9223-b6ada3b5572b"
version = "0.1.0+0"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
registries = "General"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataStructures]]
deps = ["OrderedCollections"]
git-tree-sha1 = "b0bc6d2cad1fed8b7fd59a1551a991cb3d2809e6"
registries = "General"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.19.6"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
registries = "General"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DelaunayTriangulation]]
deps = ["AdaptivePredicates", "EnumX", "ExactPredicates", "Random"]
git-tree-sha1 = "e1e28f37cbdca4b594ad86ecfe2ee8f25796ebff"
registries = "General"
uuid = "927a84f5-c5f4-47a5-9785-b46e178433df"
version = "1.7.0"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "Roots", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "2ddbc341251ed713d39e503b504593a5d6789551"
registries = "General"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.132"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
registries = "General"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.EarCut_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "e3290f2d49e661fbd94046d7e3726ffcb2d41053"
registries = "General"
uuid = "5ae413db-bbd1-5e63-b57d-d24a61df00f5"
version = "2.2.4+0"

[[deps.EnumX]]
git-tree-sha1 = "c49898e8438c828577f04b92fc9368c388ac783c"
registries = "General"
uuid = "4e289a0a-7415-4d19-859d-a7e5c4648b56"
version = "1.0.7"

[[deps.ExactPredicates]]
deps = ["IntervalArithmetic", "Random", "StaticArrays"]
git-tree-sha1 = "83231673ea4d3d6008ac74dc5079e77ab2209d8f"
registries = "General"
uuid = "429591f6-91af-11e9-00e2-59fbe8cec110"
version = "2.2.9"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d0f666deaf8099a7d7ac229a74402ada88898be1"
registries = "General"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.9.0+0"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libva_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "d9d3cd382f2c999f684e6bfa4039fcc16c153b6f"
registries = "General"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "9.0.2+0"

[[deps.FFTA]]
deps = ["AbstractFFTs", "DocStringExtensions", "LinearAlgebra", "MuladdMacro", "Primes", "Random", "Reexport"]
git-tree-sha1 = "65e55303b72f4a567a51b174dd2c47496efeb95a"
registries = "General"
uuid = "b86e33f2-c0db-4aa1-a6e0-ab43e668529e"
version = "0.3.1"

[[deps.FastInterpolations]]
deps = ["AdaptiveArrayPools", "HelpPlots", "LinearAlgebra", "Preferences", "Printf"]
git-tree-sha1 = "f7bcd496f0a2e4e1174e7e1f667f27fb671fd7df"
registries = "General"
uuid = "9ea80cae-fc13-4c00-8066-6eaedb12f34b"
version = "0.4.20"

    [deps.FastInterpolations.extensions]
    FastInterpolationsChainRulesCoreExt = "ChainRulesCore"
    FastInterpolationsColorVectorSpaceExt = ["ColorTypes", "ColorVectorSpace"]
    FastInterpolationsEnzymeExt = "Enzyme"
    FastInterpolationsForwardDiffExt = "ForwardDiff"
    FastInterpolationsRecipesBaseExt = "RecipesBase"
    FastInterpolationsSymbolicsExt = ["Symbolics", "SymbolicUtils"]

    [deps.FastInterpolations.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ColorTypes = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
    ColorVectorSpace = "c3611d14-8923-5661-9e6a-0046d554d3a4"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SymbolicUtils = "d1185830-fcd6-423d-90d6-eec64667417b"
    Symbolics = "0c5d862f-8b57-4792-8d23-62f2024744c7"

[[deps.FileIO]]
deps = ["Pkg", "Requires", "UUIDs"]
git-tree-sha1 = "6621fef488e496356c9c9625d0562c12a6070819"
registries = "General"
uuid = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
version = "1.20.0"

    [deps.FileIO.extensions]
    HTTPExt = "HTTP"

    [deps.FileIO.weakdeps]
    HTTP = "cd3eb016-35fb-5094-929b-558a96fad6f3"

[[deps.FilePaths]]
deps = ["FilePathsBase", "MacroTools", "Reexport"]
git-tree-sha1 = "a1b2fbfe98503f15b665ed45b3d149e5d8895e4c"
registries = "General"
uuid = "8fc22ac5-c921-52a6-82fd-178b2807b824"
version = "0.9.0"

    [deps.FilePaths.extensions]
    FilePathsGlobExt = "Glob"
    FilePathsURIParserExt = "URIParser"
    FilePathsURIsExt = "URIs"

    [deps.FilePaths.weakdeps]
    Glob = "c27321d9-0574-5035-807b-f59d2c89b15c"
    URIParser = "30578b45-9adc-5946-b283-645ec420af67"
    URIs = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
registries = "General"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "417289ac840d201005d9ed16789a46defccbe36d"
registries = "General"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.18.1"
weakdeps = ["PDMats", "SparseArrays", "StaticArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStaticArraysExt = "StaticArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
registries = "General"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "f85dac9a96a01087df6e3a749840015a0ca3817d"
registries = "General"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.17.1+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
registries = "General"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.FreeType]]
deps = ["CEnum", "FreeType2_jll"]
git-tree-sha1 = "907369da0f8e80728ab49c1c7e09327bf0d6d999"
registries = "General"
uuid = "b38be410-82b0-50bf-ab77-7b57e271db43"
version = "4.1.1"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "70329abc09b886fd2c5d94ad2d9527639c421e3e"
registries = "General"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.14.3+1"

[[deps.FreeTypeAbstraction]]
deps = ["BaseDirs", "ColorVectorSpace", "Colors", "FreeType", "GeometryBasics", "Mmap"]
git-tree-sha1 = "4ebb930ef4a43817991ba35db6317a05e59abd11"
registries = "General"
uuid = "663a7486-cb36-511b-a19d-713bb74d65c9"
version = "0.10.8"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
registries = "General"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.Gamma]]
deps = ["LogExpFunctions"]
git-tree-sha1 = "becc397f7cfb06e343496ae6ffb04818a851da51"
registries = "General"
uuid = "a0844989-3bd2-4988-8bea-c9407ab0941b"
version = "1.2.0"

[[deps.GeometryBasics]]
deps = ["EarCut_jll", "LinearAlgebra", "PrecompileTools", "Random", "StaticArrays"]
git-tree-sha1 = "ec46c5825710fa1a15d468acb2d93cc939a7a5fe"
registries = "General"
uuid = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
version = "0.5.13"

    [deps.GeometryBasics.extensions]
    ExtentsExt = "Extents"
    GeometryBasicsGeoInterfaceExt = "GeoInterface"
    IntervalSetsExt = "IntervalSets"

    [deps.GeometryBasics.weakdeps]
    Extents = "411431e0-e8b7-467b-b5e0-f676ba4f2910"
    GeoInterface = "cf35fbd7-0cd7-5166-be24-54bfbe79505f"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"

[[deps.GettextRuntime_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll"]
git-tree-sha1 = "45288942190db7c5f760f59c04495064eedf9340"
registries = "General"
uuid = "b0724c58-0f36-5564-988d-3bb0596ebc4a"
version = "0.22.4+0"

[[deps.Giflib_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3efbbc027441271444dcd0c0a46f2d119dc4329"
registries = "General"
uuid = "59f7168a-df46-5410-90c8-f2779963d0ec"
version = "6.1.3+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "GettextRuntime_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "ea9f1fb37ff10597353b56f3ba0ebd525acef6e0"
registries = "General"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.90.1+0"

[[deps.Graphics]]
deps = ["Colors", "LinearAlgebra", "NaNMath"]
git-tree-sha1 = "a641238db938fff9b2f60d08ed9030387daf428c"
registries = "General"
uuid = "a2bd30eb-e257-5431-a919-1863eab51364"
version = "1.1.3"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "69ffb934a5c5b7e086a0b4fee3427db2556fba6e"
registries = "General"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.16+0"

[[deps.GridLayoutBase]]
deps = ["GeometryBasics", "InteractiveUtils", "Observables"]
git-tree-sha1 = "ef70da5e123a06a29e2d6ddff0f09985bc226491"
registries = "General"
uuid = "3955a311-db13-416c-9275-1d80ed98e5e9"
version = "0.11.3"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "9d9531a9cb63a9edc33836414e82a07e81710de2"
registries = "General"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "100.14004.0+0"

[[deps.HelpPlots]]
git-tree-sha1 = "07d389d81ca31e42d68bd88cfa1e900a63b7d378"
registries = "General"
uuid = "5880b2e8-ad0a-48c9-bacd-30dc9c1357e0"
version = "1.1.0"

    [deps.HelpPlots.extensions]
    HelpPlotsExt = "Plots"

    [deps.HelpPlots.weakdeps]
    Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"

[[deps.HypergeometricFunctions]]
deps = ["Gamma", "LinearAlgebra"]
git-tree-sha1 = "31bb6c92405c084617facc1d7ed9eb6c402d061e"
registries = "General"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.30"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
registries = "General"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
registries = "General"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
registries = "General"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.ImageAxes]]
deps = ["AxisArrays", "ImageBase", "ImageCore", "Reexport", "SimpleTraits"]
git-tree-sha1 = "e12629406c6c4442539436581041d372d69c55ba"
registries = "General"
uuid = "2803e5a7-5153-5ecf-9a86-9b4c37f5f5ac"
version = "0.6.12"

[[deps.ImageBase]]
deps = ["ImageCore", "Reexport"]
git-tree-sha1 = "eb49b82c172811fd2c86759fa0553a2221feb909"
registries = "General"
uuid = "c817782e-172a-44cc-b673-b171935fbb9e"
version = "0.1.7"

[[deps.ImageCore]]
deps = ["ColorVectorSpace", "Colors", "FixedPointNumbers", "MappedArrays", "MosaicViews", "OffsetArrays", "PaddedViews", "PrecompileTools", "Reexport"]
git-tree-sha1 = "8c193230235bbcee22c8066b0374f63b5683c2d3"
registries = "General"
uuid = "a09fc81d-aa75-5fe9-8630-4744c3626534"
version = "0.10.5"

[[deps.ImageIO]]
deps = ["FileIO", "IndirectArrays", "JpegTurbo", "LazyModules", "Netpbm", "OpenEXR", "PNGFiles", "QOI", "Sixel", "TiffImages", "UUIDs", "WebP"]
git-tree-sha1 = "f0f005f997dfb8c5fe23920d99458a9619873893"
registries = "General"
uuid = "82e4d734-157c-48bb-816b-45c225c6df19"
version = "0.6.10"

[[deps.ImageMetadata]]
deps = ["AxisArrays", "ImageAxes", "ImageBase", "ImageCore"]
git-tree-sha1 = "2a81c3897be6fbcde0802a0ebe6796d0562f63ec"
registries = "General"
uuid = "bc367c6b-8a6b-528e-b4bd-a4b897500b49"
version = "0.9.10"

[[deps.Imath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "dcc8d0cd653e55213df9b75ebc6fe4a8d3254c65"
registries = "General"
uuid = "905a6f67-0a94-5f89-b386-d35d92009cd1"
version = "3.2.2+0"

[[deps.IndirectArrays]]
git-tree-sha1 = "012e604e1c7458645cb8b436f8fba789a51b257f"
registries = "General"
uuid = "9b13fd28-a010-5f03-acff-a1bbcff69959"
version = "1.0.0"

[[deps.Inflate]]
git-tree-sha1 = "d1b1b796e47d94588b3757fe84fbf65a5ec4a80d"
registries = "General"
uuid = "d25df0c9-e2be-5dd7-82c8-3ad0b3e990b9"
version = "0.1.5"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "c72458f1962faeb003bf23cbdb75164fe6280906"
registries = "General"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.4"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.Interpolations]]
deps = ["Adapt", "AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "48922d06068130f87e43edef52382e6a94305ae6"
registries = "General"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.16.3"

    [deps.Interpolations.extensions]
    InterpolationsForwardDiffExt = "ForwardDiff"
    InterpolationsUnitfulExt = "Unitful"

    [deps.Interpolations.weakdeps]
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.IntervalArithmetic]]
deps = ["CRlibm", "CoreMath", "MacroTools", "OpenBLASConsistentFPCSR_jll", "Printf", "Random", "RoundingEmulator"]
git-tree-sha1 = "1c531bf0f8a5c60a340926e058fd3f209b5eef5d"
registries = "General"
uuid = "d1acc4aa-44c8-5952-acd4-ba5d80a2a253"
version = "1.0.12"

    [deps.IntervalArithmetic.extensions]
    IntervalArithmeticArblibExt = "Arblib"
    IntervalArithmeticDiffRulesExt = "DiffRules"
    IntervalArithmeticForwardDiffExt = "ForwardDiff"
    IntervalArithmeticIntervalSetsExt = "IntervalSets"
    IntervalArithmeticIrrationalConstantsExt = "IrrationalConstants"
    IntervalArithmeticLinearAlgebraExt = "LinearAlgebra"
    IntervalArithmeticMakieExt = "Makie"
    IntervalArithmeticRecipesBaseExt = "RecipesBase"
    IntervalArithmeticSparseArraysExt = "SparseArrays"

    [deps.IntervalArithmetic.weakdeps]
    Arblib = "fb37089c-8514-4489-9461-98f9c8763369"
    DiffRules = "b552c78f-8df3-52c6-915a-8e097449b14b"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    IrrationalConstants = "92d709cd-6900-40b7-9082-c6be49f344b6"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"

[[deps.IntervalSets]]
git-tree-sha1 = "0db6aea5b64caa1c47e9fdd27394f0296f05e8bf"
registries = "General"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.15"

    [deps.IntervalSets.extensions]
    IntervalSetsMakieExt = "Makie"
    IntervalSetsRandomExt = "Random"
    IntervalSetsRecipesBaseExt = "RecipesBase"
    IntervalSetsStatisticsExt = "Statistics"

    [deps.IntervalSets.weakdeps]
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
    RecipesBase = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"

[[deps.InverseFunctions]]
git-tree-sha1 = "5cc6ad3e2bfc75a11eed92632ee341d37f4a4536"
registries = "General"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.18"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
registries = "General"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.Isoband]]
deps = ["isoband_jll"]
git-tree-sha1 = "f9b6d97355599074dc867318950adaa6f9946137"
registries = "General"
uuid = "f1662d9f-8043-43de-a69a-05efc1cc6ff4"
version = "0.1.1"

[[deps.IterTools]]
git-tree-sha1 = "42d5f897009e7ff2cf88db414a389e5ed1bdd023"
registries = "General"
uuid = "c8e1da08-722c-5040-9ed9-7db0dc04731e"
version = "1.10.0"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
registries = "General"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
registries = "General"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JSON]]
deps = ["Dates", "Logging", "Parsers", "PrecompileTools", "StructUtils", "UUIDs", "Unicode"]
git-tree-sha1 = "ef46833ad806dc03d95dbe86db3d113965c461cd"
registries = "General"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "1.12.2"

    [deps.JSON.extensions]
    JSONArrowExt = ["ArrowTypes"]

    [deps.JSON.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"

[[deps.JpegTurbo]]
deps = ["CEnum", "FileIO", "ImageCore", "JpegTurbo_jll", "TOML"]
git-tree-sha1 = "9496de8fb52c224a2e3f9ff403947674517317d9"
registries = "General"
uuid = "b835a17e-a41a-41e7-81f0-2f016b05efe0"
version = "0.1.6"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "037babc10853eeb8e585418922246cb97b8e5b74"
registries = "General"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.2.0+1"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.KernelDensity]]
deps = ["Distributions", "DocStringExtensions", "FFTA", "Interpolations", "StatsBase"]
git-tree-sha1 = "9eda8292dd3268b3b7ec9df21bbfac24e177ec52"
registries = "General"
uuid = "5ab0869b-81aa-558d-bb23-cbf5423bbe9b"
version = "0.6.12"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "059aabebaa7c82ccb853dd4a0ee9d17796f7e1bc"
registries = "General"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.3+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "39bca05343661c347aae0bca57a5994a0bf4f08d"
registries = "General"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.2.0+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e5b100780d4d30d63b4618d7930d48af409c1772"
registries = "General"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "23.1.1+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "f88f3ccef05a6a72a0cf0ed417c8fd68530f4ab2"
registries = "General"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.1"

[[deps.LazyModules]]
git-tree-sha1 = "a560dd966b386ac9ae60bdd3a3d3a326062d3c3e"
registries = "General"
uuid = "8cdb02fc-e678-4876-92c5-9defec4f444e"
version = "0.3.1"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "1.0.0"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "Zstd_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.22.0+0"

[[deps.LibGit2]]
deps = ["LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "PCRE2_jll", "Zlib_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.9.7+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "OpenSSL_jll", "Zlib_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.104+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "c8da7e6a91781c41a863611c7e966098d783c57a"
registries = "General"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.4.7+0"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
registries = "General"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
registries = "General"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b8a91037379e1fd661e9b5ff3d7a770424b1f9f2"
registries = "General"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.42.4+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "aebd334d06cee9f24cea70bd19a39749daf73881"
registries = "General"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.3+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9e887184f306b28dbfcff88cefbb0ec80f1aa9e0"
registries = "General"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.42.4+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.13.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "28d620bcdb37a3fb02de9f521928ee453690f414"
registries = "General"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "1.0.3"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
registries = "General"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
registries = "General"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Makie]]
deps = ["Animations", "Base64", "CRC32c", "ColorBrewer", "ColorSchemes", "ColorTypes", "Colors", "ComputePipeline", "Contour", "Dates", "DelaunayTriangulation", "Distributions", "DocStringExtensions", "Downloads", "FFMPEG_jll", "FastInterpolations", "FileIO", "FilePaths", "FixedPointNumbers", "Format", "FreeType", "FreeTypeAbstraction", "GeometryBasics", "GridLayoutBase", "ImageBase", "ImageIO", "InteractiveUtils", "Interpolations", "IntervalSets", "InverseFunctions", "Isoband", "KernelDensity", "LaTeXStrings", "LinearAlgebra", "MacroTools", "Markdown", "MathTeXEngine", "Observables", "OffsetArrays", "PNGFiles", "Packing", "Pkg", "PlotUtils", "PolygonOps", "PrecompileTools", "Printf", "REPL", "Random", "RelocatableFolders", "Scratch", "ShaderAbstractions", "SignedDistanceFields", "SparseArrays", "Statistics", "StatsBase", "StatsFuns", "StructArrays", "TriplotBase", "UnicodeFun", "Unitful"]
git-tree-sha1 = "5fbafd8aa82e808712f7dee8b52ef87118243fd6"
registries = "General"
uuid = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
version = "0.24.16"

    [deps.Makie.extensions]
    MakieDynamicQuantitiesExt = "DynamicQuantities"

    [deps.Makie.weakdeps]
    DynamicQuantities = "06fc5a27-2a28-4c7c-a15d-362465fb6821"

[[deps.MappedArrays]]
git-tree-sha1 = "0ee4497a4e80dbd29c058fcee6493f5219556f40"
registries = "General"
uuid = "dbb5928d-eab1-5f90-85c2-b9b0edb7c900"
version = "0.4.3"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MathTeXEngine]]
deps = ["AbstractTrees", "Automa", "DataStructures", "FreeTypeAbstraction", "GeometryBasics", "LaTeXStrings", "REPL", "RelocatableFolders", "UnicodeFun"]
git-tree-sha1 = "aa1078778be5a8e5259ff04fbc3d258b3e78d464"
registries = "General"
uuid = "0a4f8689-d25c-4efe-a92b-7142dfc1aa53"
version = "0.6.9"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
registries = "General"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.MosaicViews]]
deps = ["MappedArrays", "OffsetArrays", "PaddedViews", "StackViews"]
git-tree-sha1 = "7b86a5d4d70a9f5cdf2dacb3cbe6d251d1a61dbe"
registries = "General"
uuid = "e94cdb99-869f-56ef-bcf0-1ae2bcbe0389"
version = "0.3.4"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2026.10.20"

[[deps.MuladdMacro]]
deps = ["PrecompileTools"]
git-tree-sha1 = "283bf85d4a767481dd924dff0eee1735e95f449e"
registries = "General"
uuid = "46d2c3a1-f734-5fdb-9937-b9b9aeba4221"
version = "0.2.7"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "dbd2e8cd2c1c27f0b584f6661b4309609c5a685e"
registries = "General"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.4"

[[deps.Netpbm]]
deps = ["FileIO", "ImageCore", "ImageMetadata"]
git-tree-sha1 = "d92b107dbb887293622df7697a2223f9f8176fcd"
registries = "General"
uuid = "f09324ee-3d7c-5217-9330-fc30815ba969"
version = "1.1.1"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.Observables]]
git-tree-sha1 = "7438a59546cf62428fc9d1bc94729146d37a7225"
registries = "General"
uuid = "510215fc-4207-5dde-b226-833fc4488ee2"
version = "0.5.5"

[[deps.OffsetArrays]]
git-tree-sha1 = "117432e406b5c023f665fa73dc26e79ec3630151"
registries = "General"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.17.0"
weakdeps = ["Adapt"]

    [deps.OffsetArrays.extensions]
    OffsetArraysAdaptExt = "Adapt"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6aa4566bb7ae78498a5e68943863fa8b5231b59"
registries = "General"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.6+0"

[[deps.OpenBLASConsistentFPCSR_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "38a93f17e431141c6470bb67a88952a7c4f0e928"
registries = "General"
uuid = "6cdc7f73-28fd-5e50-80fb-958a8875b1af"
version = "0.3.34+0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.30+0"

[[deps.OpenEXR]]
deps = ["Colors", "FileIO", "OpenEXR_jll"]
git-tree-sha1 = "97db9e07fe2091882c765380ef58ec553074e9c7"
registries = "General"
uuid = "52e1d378-f018-4a11-a4be-720524705ac7"
version = "0.3.3"

[[deps.OpenEXR_jll]]
deps = ["Artifacts", "Imath_jll", "JLLWrappers", "Libdl", "OpenJPH_jll", "Zlib_jll", "Zstd_jll", "libdeflate_jll"]
git-tree-sha1 = "eb47260eaf61dca5c0e17bd126f4426edac35975"
registries = "General"
uuid = "18a262bb-aa17-5467-a713-aee519bc75cb"
version = "3.5.2+0"

[[deps.OpenJPH_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libtiff_jll"]
git-tree-sha1 = "1b1f3cabb1130670812b848f4623d69d578ea805"
registries = "General"
uuid = "95196869-6d61-5868-8eee-c38c33804e0c"
version = "0.32.0+0"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.8+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
registries = "General"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e2bb57a313a74b8104064b7efd01406c0a50d2ff"
registries = "General"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.6.1+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "b079a6affebde167dad8ffe0d670b53917fbcb68"
registries = "General"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "2.0.3"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.47.0+0"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "123266c25174ef6c8d4718920abc206452cf8de6"
registries = "General"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.41"
weakdeps = ["StatsBase"]

    [deps.PDMats.extensions]
    StatsBaseExt = "StatsBase"

[[deps.PNGFiles]]
deps = ["Base64", "CEnum", "ImageCore", "IndirectArrays", "OffsetArrays", "libpng_jll"]
git-tree-sha1 = "32b657a0d57c310a1a172bfc8c8cf68c5e674323"
registries = "General"
uuid = "f57f5aa1-a3ce-4bc8-8ab9-96f992907883"
version = "0.4.5"

[[deps.Packing]]
deps = ["GeometryBasics"]
git-tree-sha1 = "bc5bf2ea3d5351edf285a06b0016788a121ce92c"
registries = "General"
uuid = "19eb6ba3-879d-56ad-ad62-d5c202156566"
version = "0.5.1"

[[deps.PaddedViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "0fac6313486baae819364c52b4f483450a9d793f"
registries = "General"
uuid = "5432bcbf-9aad-5242-b902-cca2824c8663"
version = "0.5.12"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1912a9f1b9ca55005b03ba075f8e19993583e237"
registries = "General"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.58.2+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools"]
git-tree-sha1 = "663e8b48b789916221e0765393b289ca6c88f24e"
registries = "General"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "3.0.0"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "e4a6721aa89e62e5d4217c0b21bd714263779dda"
registries = "General"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.46.4+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "Zstd_jll", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.13.0"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PkgVersion]]
deps = ["Pkg"]
git-tree-sha1 = "f9501cc0430a26bc3d156ae1b5b0c1b47af4d6da"
registries = "General"
uuid = "eebad327-c553-4316-9ea0-9fa01ccd7688"
version = "0.3.3"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Reexport", "Statistics"]
git-tree-sha1 = "ddcc36fd83fb4cd459a53c891981697bde0d3de6"
registries = "General"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.5.1"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
registries = "General"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

[[deps.PolygonOps]]
git-tree-sha1 = "77b3d3605fc1cd0b42d95eba87dfcd2bf67d5ff6"
registries = "General"
uuid = "647866c9-e3ac-4575-94e7-e3d426903924"
version = "0.1.2"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "edbeefc7a4889f528644251bdb5fc9ab5348bc2c"
registries = "General"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.4"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "aef1987d90dcc2e2cbd919ad10b2d25bcce4f418"
registries = "General"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.6.1"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
registries = "General"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.ProgressMeter]]
deps = ["Printf"]
git-tree-sha1 = "d72534986f4a4641b4d2492a154ec0b0e6985284"
registries = "General"
uuid = "92933f4c-e287-5a05-a399-4b506db050ca"
version = "1.12.0"
weakdeps = ["Distributed"]

    [deps.ProgressMeter.extensions]
    ProgressMeterDistributedExt = "Distributed"

[[deps.PtrArrays]]
git-tree-sha1 = "4fbbafbc6251b883f4d2705356f3641f3652a7fe"
registries = "General"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.4.0"

[[deps.QOI]]
deps = ["ColorTypes", "FileIO", "FixedPointNumbers"]
git-tree-sha1 = "472daaa816895cb7aee81658d4e7aec901fa1106"
registries = "General"
uuid = "4b34888f-f399-49d4-9bb3-47ed5cae4e65"
version = "1.0.2"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "5e8e8b0ab68215d7a2b14b9921a946fee794749e"
registries = "General"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.3"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["Base64", "Dates", "FileWatching", "InteractiveUtils", "JuliaSyntaxHighlighting", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.RangeArrays]]
git-tree-sha1 = "b9039e93773ddcfc828f12aadf7115b4b4d225f5"
registries = "General"
uuid = "b3c3ace0-ae52-54e7-9d0b-2c1406fd6b9d"
version = "0.3.2"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "1342a47bf3260ee108163042310d26f2be5ec90b"
registries = "General"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.5"
weakdeps = ["FixedPointNumbers"]

    [deps.Ratios.extensions]
    RatiosFixedPointNumbersExt = "FixedPointNumbers"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
registries = "General"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
registries = "General"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
registries = "General"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "5b3d50eb374cea306873b371d3f8d3915a018f0b"
registries = "General"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.9.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6d40b2fe70437b01397d2a4d5b020008da4e7019"
registries = "General"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.2+0"

[[deps.Roots]]
deps = ["Accessors", "CommonSolve", "Printf"]
git-tree-sha1 = "e6ffa7bd4f8d0b8744d18f219304738d952f9a37"
registries = "General"
uuid = "f2b01f46-fcfa-551c-844a-d8ac1e96c665"
version = "3.0.11"

    [deps.Roots.extensions]
    RootsChainRulesCoreExt = "ChainRulesCore"
    RootsForwardDiffExt = "ForwardDiff"
    RootsIntervalRootFindingExt = "IntervalRootFinding"
    RootsSymPyExt = "SymPy"
    RootsSymPyPythonCallExt = "SymPyPythonCall"
    RootsUnitfulExt = "Unitful"

    [deps.Roots.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    IntervalRootFinding = "d2bf35a9-74e0-55ec-b149-d360ff49b807"
    SymPy = "24249f21-da20-56a4-8eb1-6a02cf4ae2e6"
    SymPyPythonCall = "bc8888f7-b21e-4b7c-a06a-5d9c9496438c"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.RoundingEmulator]]
git-tree-sha1 = "40b9edad2e5287e05bd413a38f61a8ff55b9557b"
registries = "General"
uuid = "5eaf0fd0-dfba-4ccb-bf02-d820a40db705"
version = "0.2.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "1.0.0"

[[deps.SIMD]]
deps = ["PrecompileTools"]
git-tree-sha1 = "37ac518b3c924f110d82d50173eaf4ebeaf27ad7"
registries = "General"
uuid = "fdea26ae-647d-5447-a871-4b548cad5224"
version = "3.8.1"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "9b81b8393e50b7d4e6d0a9f14e192294d3b7c109"
registries = "General"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.3.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.ShaderAbstractions]]
deps = ["ColorTypes", "FixedPointNumbers", "GeometryBasics", "LinearAlgebra", "Observables", "StaticArrays"]
git-tree-sha1 = "57aa595158717ef165e6f5ab639fe2e3178c0a2b"
registries = "General"
uuid = "65257c39-d410-5151-9873-9b3e5be5013e"
version = "0.5.1"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"
version = "1.11.0"

[[deps.SignedDistanceFields]]
deps = ["Statistics"]
git-tree-sha1 = "3949ad92e1c9d2ff0cd4a1317d5ecbba682f4b92"
registries = "General"
uuid = "73760f76-fbc4-59ce-8f25-708e95d2df96"
version = "0.4.1"

[[deps.SimpleTraits]]
deps = ["InteractiveUtils", "MacroTools"]
git-tree-sha1 = "7ddb0b49c109481b046972c0e4ab02b2127d6a75"
registries = "General"
uuid = "699a6c99-e7fa-54fc-8d76-47d257e15c1d"
version = "0.9.6"

[[deps.Sixel]]
deps = ["Dates", "FileIO", "ImageCore", "IndirectArrays", "OffsetArrays", "REPL", "libsixel_jll"]
git-tree-sha1 = "2c79185e5261b159474903598c571ddd9f12ff7b"
registries = "General"
uuid = "45858cf5-a6b0-47a3-bbea-62219f50df47"
version = "0.1.6"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "13cd91cc9be159e3f4d95b857fa2aa383b53772a"
registries = "General"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.3"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.13.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "429071b23f4c9a13fb6582f807cc2ef454082408"
registries = "General"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.9.0"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StackViews]]
deps = ["OffsetArrays"]
git-tree-sha1 = "be1cf4eb0ac528d96f5115b4ed80c26a8d8ae621"
registries = "General"
uuid = "cae243ae-269e-4f55-b966-ac2d0dc13c15"
version = "0.1.2"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "de349d5585559b692f518b6d3fc7c179d64b2364"
registries = "General"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.23"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
registries = "General"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "e2b53ce13a53367e96601081e33d34746b571bad"
registries = "General"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.5"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "178ed29fd5b2a2cfc3bd31c13375ae925623ff36"
registries = "General"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.8.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "IrrationalConstants", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "adb9da019510162e67a4493fc235c23203d8b09e"
registries = "General"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.13"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "91a5737baed20ee31f3faea0e51f57461f6a689e"
registries = "General"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "2.2.1"
weakdeps = ["ChainRulesCore", "InverseFunctions"]

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

[[deps.StructArrays]]
deps = ["ConstructionBase", "DataAPI", "Tables"]
git-tree-sha1 = "4daaddbe37aa80b4551bf7c56adf53e7cfcdf35a"
registries = "General"
uuid = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
version = "0.7.4"

    [deps.StructArrays.extensions]
    AdaptExt = "Adapt"
    GPUArraysCoreExt = "GPUArraysCore"
    KernelAbstractionsExt = "KernelAbstractions"
    LinearAlgebraExt = "LinearAlgebra"
    SparseArraysExt = "SparseArrays"
    StaticArraysExt = "StaticArrays"

    [deps.StructArrays.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.StructUtils]]
deps = ["Dates", "UUIDs"]
git-tree-sha1 = "044ed182312a8ad0f28437f048f3e1eae9093a80"
registries = "General"
uuid = "ec057cc2-7a8d-4b58-b3b3-92acb9f63b42"
version = "2.11.1"

    [deps.StructUtils.extensions]
    StructUtilsDataFramesExt = ["DataFrames"]
    StructUtilsLazilyInitializedFieldsExt = ["LazilyInitializedFields"]
    StructUtilsMeasurementsExt = ["Measurements"]
    StructUtilsStaticArraysCoreExt = ["StaticArraysCore"]
    StructUtilsTablesExt = ["Tables"]

    [deps.StructUtils.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    LazilyInitializedFields = "0e77f7df-68c5-4e49-93ce-4cd80f5598bf"
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.10.1+0"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
registries = "General"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "a94d9bdda1b7bed0046cea645639ab3f62196fac"
registries = "General"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.14.0"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
registries = "General"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TiffImages]]
deps = ["CodecZstd", "ColorTypes", "DataStructures", "DocStringExtensions", "FileIO", "FixedPointNumbers", "IndirectArrays", "Inflate", "Mmap", "OffsetArrays", "PkgVersion", "PrecompileTools", "ProgressMeter", "SIMD", "UUIDs"]
git-tree-sha1 = "9ca5f1f2d42f80df4b8c9f6ab5a64f438bbd9976"
registries = "General"
uuid = "731e570b-9d59-4bfa-96dc-6df516fadf69"
version = "0.11.9"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
registries = "General"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
registries = "General"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.TriplotBase]]
git-tree-sha1 = "4d4ed7f294cda19382ff7de4c137d24d16adc89b"
registries = "General"
uuid = "981d1d27-644d-49a2-9326-4793e63143c3"
version = "0.1.0"

[[deps.URIs]]
deps = ["Serialization"]
git-tree-sha1 = "50eda8011f098869a76da69a524ff59e0298711a"
registries = "General"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.2"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
registries = "General"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "1f0f9f401753701a7e4113b5056ca38d33875b55"
registries = "General"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.29.0"

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    ForwardDiffExt = "ForwardDiff"
    InverseFunctionsUnitfulExt = "InverseFunctions"
    LatexifyExt = ["Latexify", "LaTeXStrings"]
    NaNMathExt = "NaNMath"
    PrintfExt = "Printf"

    [deps.Unitful.weakdeps]
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"
    LaTeXStrings = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
    Latexify = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
    NaNMath = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
    Printf = "de0858da-6303-5e67-8744-51eddeeeb8d7"

[[deps.WebP]]
deps = ["CEnum", "ColorTypes", "FileIO", "FixedPointNumbers", "ImageCore", "libwebp_jll"]
git-tree-sha1 = "aa1ca3c47f119fbdae8770c29820e5e6119b83f2"
registries = "General"
uuid = "e3aaa7dc-3e4b-44e0-be63-ffb868ccd7c1"
version = "0.1.3"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "248a7031b3da79a127f14e5dc5f417e26f9f6db7"
registries = "General"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "1.1.0"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e52eca002a11c30a858185efdfb15311e1c7a6bf"
registries = "General"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.4+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "ce91b54a5f90c4f27df6950706234b34e49cf79e"
registries = "General"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.14+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
registries = "General"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
registries = "General"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "1a4a26870bf1e5d26cd585e38038d399d7e65706"
registries = "General"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.8+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "75e00946e43621e09d431d9b95818ee751e6b2ef"
registries = "General"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.2+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a54cf54677c9f6eac0d97e9d757c233b56bc21b9"
registries = "General"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.13+0"

[[deps.Xorg_libpciaccess_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "58972370b81423fc546c56a60ed1a009450177c3"
registries = "General"
uuid = "a65dc6b1-eb27-53a1-bb3e-dea574b5389e"
version = "0.19.0+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
registries = "General"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
registries = "General"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.2+0"

[[deps.Zstd_jll]]
deps = ["CompilerSupportLibraries_jll", "Libdl"]
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.isoband_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "51b5eeb3f98367157a7a12a1fb0aa5328946c03c"
registries = "General"
uuid = "9a68df92-36a6-505f-a73e-abb412b6bfb4"
version = "0.2.3+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1210ba774d3427387d307bf1f416d699b7c39417"
registries = "General"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.15.1+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "cb007192783c56d8249db4cf0e3495001edfe414"
registries = "General"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.17.5+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.libdeflate_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7ee221abc4f125ce18e73d48367cde0e16bc93b9"
registries = "General"
uuid = "46979653-d7f6-5232-b59e-dd310c4598de"
version = "1.26.0+0"

[[deps.libdrm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libpciaccess_jll"]
git-tree-sha1 = "28e57478e8a160d346a19c28b3fffb9273bcc9c2"
registries = "General"
uuid = "8e53e030-5e6c-5a89-a30b-be5b7263a166"
version = "2.4.134+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "646634dd19587a56ee2f1199563ec056c5f228df"
registries = "General"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.4+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "1fcd6cf05d23adab0b5ffc496d020537215751dc"
registries = "General"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.59+1"

[[deps.libsixel_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "libpng_jll"]
git-tree-sha1 = "e067c8bae65bb40866552296a2d5b4dc65b8928f"
registries = "General"
uuid = "075b6546-f08a-558a-be8f-8157d0f608a5"
version = "1.80.702+0"

[[deps.libva_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll", "Xorg_libXfixes_jll", "libdrm_jll"]
git-tree-sha1 = "7dbf96baae3310fe2fa0df0ccbb3c6288d5816c9"
registries = "General"
uuid = "9a156e7d-b971-5f62-b2c9-67348b8fb97c"
version = "2.23.0+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll"]
git-tree-sha1 = "11e1772e7f3cc987e9d3de991dd4f6b2602663a5"
registries = "General"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.8+0"

[[deps.libwebp_jll]]
deps = ["Artifacts", "Giflib_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libglvnd_jll", "Libtiff_jll", "libpng_jll"]
git-tree-sha1 = "52d3b9475133c3bc8c0a7f90f18bfc8cdb5a443a"
registries = "General"
uuid = "c5f90fcd-3b7e-5836-afba-fc50a0988cb2"
version = "1.6.1+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.70.0+0"

[[deps.p7zip_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.8.3+0"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "14cc7083fc6dff3cc44f2bc435ee96d06ed79aa7"
registries = "General"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "10164.0.1+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "e7b67590c14d487e734dcb925924c5dc43ec85f3"
registries = "General"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "4.1.0+0"

[registries.General]
url = "https://github.com/JuliaRegistries/General.git"
uuid = "23338594-aafe-5451-b93e-139f81909106"
"""

# ╔═╡ Cell order:
# ╟─a280d3b4-586c-5857-9c1a-bad04fb4be60
# ╟─283d26b1-2f3f-425b-98e1-474203e2f138
# ╟─614433d6-992e-5ce2-8a16-735acdbcd9e8
# ╟─1f2ee96b-c3ba-5cac-a0c9-d913c520bbbb
# ╠═22410ae8-1d18-5904-bdb8-29f4c76c856d
# ╟─6254f1a3-8068-58e9-bf10-dd7288275cf8
# ╟─880205f2-cfb0-5bdb-8603-cfbf30231f65
# ╟─2d5a2166-6eef-5d23-b56d-4d6579bf7df2
# ╟─21739154-dbe7-5b82-9689-a16e13f3ea96
# ╟─44d388bf-a189-53cd-bd74-aae07e13b919
# ╠═8c19fde0-d47b-5170-81f6-cdbe285150e2
# ╠═87cf532c-7c2f-5f8a-980a-87fb12d1ace1
# ╠═b5a6be33-c0e4-5e5d-935d-8f6cc0af25fe
# ╟─93552d1e-6365-5451-9ec1-1f7521308a02
# ╠═865abaf3-04ed-5edd-8e10-77ffc026490e
# ╠═9f2c268c-8700-5753-aeb2-325ae8e11312
# ╠═8b469dda-5ba6-5b91-8b58-5242402c8992
# ╟─54f09c01-a1ce-497b-aeab-9f3379f9889d
# ╟─aac13d7d-f036-5545-b4bd-e6d7f576e6ee
# ╟─4e47fd86-d45d-5f08-84d9-76d33547e2d2
# ╠═95d1e9f6-b395-5e59-bc71-38b7cdd42cf8
# ╠═4bd5c2db-9789-571e-b687-01d565e70f78
# ╠═cf451b06-86ff-5148-9e50-dc53254a999b
# ╠═66351b38-9d72-5278-9004-727692434b75
# ╠═c1d268f6-1227-54c8-b82c-e95c9e41b043
# ╟─eb6d7923-e9cc-5267-be17-9197b28bbc05
# ╟─b6d3cb98-7333-5c4f-986e-9d00e24a5ff4
# ╟─bec82409-8c16-5f1a-a32f-1fa297473cad
# ╟─f09c41e9-fd0a-5d29-b8eb-4d08aeb201d9
# ╟─d06684f6-bd62-59b9-b103-680a2929725f
# ╠═838da427-2e6c-53d5-bd62-dfbd36eda11d
# ╟─972d5f51-264b-5420-bd19-46afc1207e68
# ╠═2aec1c73-d8b6-5cf1-a8af-b2a98e99edcc
# ╟─1ab97230-bd3b-4b2e-b14c-fcc379b5d0d3
# ╟─aa7aeb34-8c99-5baf-990b-49b1c9cd37f6
# ╠═463dff7c-36c6-51b5-92da-afc00ad3c9e0
# ╠═5bc07af6-db00-5134-94ac-a564520c5d71
# ╠═1061c358-1f95-5d23-aef5-71916ad1ebb1
# ╟─815f5c7b-6b54-54bf-8760-b77442e87cbb
# ╠═f25b5baf-e24d-5af4-9b33-d69eddc4e899
# ╟─14c5faa4-1e98-5439-a9f7-351d8ba8eeef
# ╟─e7593359-46f3-4104-b384-95a6e0db02d5
# ╠═b99639d0-0262-5261-9d46-09eb93600ffc
# ╟─21b7a84e-d406-59b8-b58f-11ae99d10ddb
# ╟─739f977d-424e-5bb8-a820-1dfed42c534c
# ╟─9755c075-0984-5c72-93fd-852c38450029
# ╟─0ae15272-54c6-51bf-8c02-8a024419c8bd
# ╠═2545bc50-7435-5fb3-a7ba-988c29555731
# ╠═8c34cab4-1b30-593c-bfcd-b6e738e437ad
# ╟─fd370332-bdf0-4cf6-8166-37f1c837d614
# ╟─b42ac46c-1ff5-58c6-b8c1-dc89b453fbc4
# ╠═6a31edf9-f251-5b85-b7ce-33c5446a7401
# ╠═40696d72-dae6-5580-9bb2-0336dcedc4cb
# ╠═7738aea1-2e34-44e6-9410-0fd852f3d230
# ╠═e6fee69a-24a0-52b0-9b53-289dc60c9e4d
# ╠═45657bac-da48-58f9-abe5-d0a25b492f65
# ╟─669e9e7b-6806-5679-ac21-7a094ec942e9
# ╟─81655b0e-8ed5-51c4-9cf6-f960a7ff1d60
# ╟─0b2cb819-7724-5e46-9daa-728c25c3aadf
# ╟─098dc3c4-b1e8-5c27-8ce0-22ab68a0c53e
# ╠═2e42b110-cf6e-55dc-94c9-1df91e086e8d
# ╟─f1352af5-44a3-56f2-9275-320f655c5522
# ╠═de3b72e1-8186-5701-bbef-022f12cd21fe
# ╟─5d643d91-c823-5432-8757-06e4edb95539
# ╟─1653e7b9-8155-56ff-b519-2c58f2d6fc28
# ╠═8d9fe6e8-2081-5e5c-bd44-140f4891fe52
# ╠═b29d08d4-dede-5760-bc09-01f41d573787
# ╟─8ad94f7a-8c04-534b-af2c-a1542dab0d47
# ╟─3c3bebee-e019-5997-8433-9be0a3516dde
# ╟─25fa19f2-8383-513e-a786-c48c341b7369
# ╟─e2cf19ee-50b9-535e-99e3-0a676eb38f20
# ╠═7e2be8bb-66f6-5d53-a271-d3edee5a54db
# ╠═fadf156b-fb9e-5c66-bf70-97d6dfc9eb25
# ╟─ae4b5d84-ff2d-5179-99ef-6eeec62d8398
# ╟─c7831b93-8a60-5145-bd3e-0ac6a0d585c0
# ╟─2bca3644-6e52-5cc3-92b3-cdd417fc33aa
# ╟─4d7ea591-ff9f-57c4-91ae-d7b01508c90b
# ╠═5d9a9d50-72ec-5623-a789-a09bc3cf8e9d
# ╠═697920c7-79e7-556d-90e0-cc0ea93ff529
# ╟─095f88e4-d95f-5f63-b9f5-8093e7da6967
# ╟─680c73b1-fa61-5f98-a966-5fc25d2868c1
# ╟─fe775ab5-bc68-52f2-806d-e5ed6ba3e718
# ╠═0a499c23-e582-5289-87d8-8c8a2cc94ff2
# ╟─10ffce3e-b291-56a9-9a95-96991783df4b
# ╟─0d62907f-d337-5306-b425-8a9e4da0a7a8
# ╟─2c5d2159-8022-54bc-b02b-0b453802d8f8
# ╟─1871fd91-a3da-56cc-b5b4-a5e589edebf4
# ╠═844eda92-7978-5365-89ed-f6ec02ae4141
# ╠═13e4ca95-8219-5958-b4b7-b58d59c0d604
# ╠═913b2bbd-bb43-532e-9cf6-59af771520ce
# ╠═6d2dafab-9bd2-5707-8508-dcf3c4569b12
# ╠═9330f822-251a-5255-90d1-27109fe4d060
# ╠═d079379c-7ba6-5831-9407-f81a59332387
# ╠═72b26594-2349-54d0-9878-15f1e66c9ab9
# ╠═94ddea7e-f5c8-5a85-bfa8-3ef3c07f70fb
# ╟─fb11168a-67b1-5b02-abff-392ee7b434c7
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
