//go:generate bash -c "rm -f CH05_SEC03_1_Kmeans*.png"
//go:generate gd -o CH05_SEC03_1_Kmeans.md CH05_SEC03_1_Kmeans.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"
	"sort"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Training and testing set sizes
	const (
		n1 = 100 // Train
		n2 = 50  // Test
	)
	rnd := rand.New(rand.NewSource(1))

	// Random ellipse 1 centered at (0,0)
	a := ellipse(rnd, n1+n2, plotter.XY{}, plotter.XY{X: 1, Y: 0.5})
	// Random ellipse 2 centered at (1,-2), rotated by pi/4
	b := rotated(ellipse(rnd, n1+n2, plotter.XY{X: 1, Y: -2}, plotter.XY{X: 1, Y: 0.2}), math.Pi/4)

	p := plot.New()
	p.Add(scatter(a[:n1], red, 2.5, draw.CircleGlyph{}), scatter(b[:n1], blue, 2.5, draw.CircleGlyph{}))
	img := vgimg.New(16*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// Training set
	y := stack(b[:n1], a[:n1])

	// Four steps of the k-means algorithm
	g := mat.NewDense(2, 2, []float64{
		-1, 0,
		1, 0,
	}) // Initial guess
	var plots []*plot.Plot
	for range 4 {
		labels, _ := assign(y, g)
		classes := make([]plotter.XYs, 2)
		for i, l := range labels {
			classes[l] = append(classes[l], plotter.XY{X: y.At(i, 0), Y: y.At(i, 1)})
		}
		p := plot.New()
		p.Add(
			scatter(classes[0], red, 2, draw.CircleGlyph{}),
			scatter(classes[1], blue, 2, draw.CircleGlyph{}),
			scatter(columns(g, 0, 2, 0, 1), color.Black, 9, star{}),
		)
		plots = append(plots, p)
		moveCenters(g, y, labels)
	}
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide k-means clustering, so it is in the helper code below. The
	steps above (circles) have not yet reached its result (stars).
	*/

	c := kMeans(rnd, y, 2, 10)
	p = plot.New()
	p.Add(
		scatter(columns(g, 0, 2, 0, 1), color.Black, 6, draw.CircleGlyph{}),
		scatter(columns(c, 0, 2, 0, 1), color.Black, 8, star{}),
	)
	p.X.Padding, p.Y.Padding = 10, 10
	img = vgimg.New(14*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	// The clusters are separated by the line that is equally far from the centers
	midX, midY := (c.At(0, 0)+c.At(1, 0))/2, (c.At(0, 1)+c.At(1, 1))/2
	slope := (c.At(1, 1) - c.At(0, 1)) / (c.At(1, 0) - c.At(0, 0))
	xSep := []float64{-1, 2}
	ySep := []float64{midY - (xSep[0]-midX)/slope, midY - (xSep[1]-midX)/slope}

	// Training data, and error on test data
	plots = nil
	for _, set := range [][2]plotter.XYs{{a[:n1], b[:n1]}, {a[n1:], b[n1:]}} {
		p := plot.New()
		p.Add(
			scatter(set[0], red, 2.5, draw.CircleGlyph{}),
			scatter(set[1], blue, 2.5, draw.CircleGlyph{}),
			line(xSep, ySep, color.Black),
		)
		p.X.Min, p.X.Max = -2, 4
		p.Y.Min, p.Y.Max = -3, 2
		plots = append(plots, p)
	}
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1, plots...)
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide hierarchical clustering or plots of dendrograms either.
	The helper code joins the closest pair of clusters until only one is left, using
	the mean distance between their points.
	*/

	merges := averageLinkage(stack(b[:50], a[:50]))
	tree := dendrogram(merges, 0.85*merges[len(merges)-1].height)
	tree.HideX()
	img = vgimg.New(18*vg.Centimeter, 16*vg.Centimeter)
	tree.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	img = vgimg.New(18*vg.Centimeter, 16*vg.Centimeter)
	leafPlot(merges).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Indices of the points in the order that they are in the dendrogram. The first half are from the rotated ellipse.")
}

/*{md}
The code below is helper code only.
*/

// ellipse returns n normally distributed points with the given center and
// standard deviations.
func ellipse(rnd *rand.Rand, n int, center, sigma plotter.XY) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		xy[i] = plotter.XY{X: center.X + sigma.X*rnd.NormFloat64(), Y: center.Y + sigma.Y*rnd.NormFloat64()}
	}
	return xy
}

// rotated returns xy rotated about the origin by theta.
func rotated(xy plotter.XYs, theta float64) plotter.XYs {
	sin, cos := math.Sincos(theta)
	dst := make(plotter.XYs, len(xy))
	for i, p := range xy {
		dst[i] = plotter.XY{X: cos*p.X - sin*p.Y, Y: sin*p.X + cos*p.Y}
	}
	return dst
}

var (
	red  = color.RGBA{R: 255, A: 255}
	blue = color.RGBA{B: 255, A: 255}
)

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

// stack returns a matrix with a row for each point in a and then in b.
func stack(a, b plotter.XYs) *mat.Dense {
	dst := mat.NewDense(len(a)+len(b), 2, nil)
	for i, p := range slices.Concat(a, b) {
		dst.SetRow(i, []float64{p.X, p.Y})
	}
	return dst
}

// columns returns the elements of rows from up to to of a, using columns i and j
// as the x and y values.
func columns(a mat.Matrix, from, to, i, j int) plotter.XYs {
	xy := make(plotter.XYs, 0, to-from)
	for r := from; r < to; r++ {
		xy = append(xy, plotter.XY{X: a.At(r, i), Y: a.At(r, j)})
	}
	return xy
}

// star is a glyph that is a star with five points.
type star struct{}

var _ draw.GlyphDrawer = star{}

func (star) DrawGlyph(c *draw.Canvas, sty draw.GlyphStyle, pt vg.Point) {
	var p vg.Path
	for i := range 10 {
		r := sty.Radius
		if i%2 == 1 {
			r *= 0.38
		}
		sin, cos := math.Sincos(math.Pi/2 + float64(i)*math.Pi/5)
		corner := vg.Point{X: pt.X + r*vg.Length(cos), Y: pt.Y + r*vg.Length(sin)}
		if i == 0 {
			p.Move(corner)
		} else {
			p.Line(corner)
		}
	}
	p.Close()
	c.SetColor(sty.Color)
	c.Fill(p)
}

// assign returns the index of the center nearest to each row of x, and the sum
// of the squared distances to them.
func assign(x, centers *mat.Dense) (labels []int, sum float64) {
	rows, _ := x.Dims()
	labels = make([]int, rows)
	for i := range labels {
		var d float64
		labels[i], d = nearest(centers, x.RawRowView(i))
		sum += d * d
	}
	return labels, sum
}

// nearest returns the index of the row of centers nearest to pt, and its
// distance.
func nearest(centers *mat.Dense, pt []float64) (idx int, dist float64) {
	dist = math.Inf(1)
	rows, _ := centers.Dims()
	for i := range rows {
		d := floats.Distance(centers.RawRowView(i), pt, 2)
		if d < dist {
			idx, dist = i, d
		}
	}
	return idx, dist
}

// moveCenters sets each row of centers to the mean of the rows of x that have
// its index as their label. Centers without any rows are not moved.
func moveCenters(centers, x *mat.Dense, labels []int) {
	k, cols := centers.Dims()
	for i := range k {
		sum := make([]float64, cols)
		var n float64
		for j, l := range labels {
			if l == i {
				floats.Add(sum, x.RawRowView(j))
				n++
			}
		}
		if n != 0 {
			floats.ScaleTo(centers.RawRowView(i), 1/n, sum)
		}
	}
}

// drawTiles draws the plots in p to dc as a grid with the given number of
// columns.
func drawTiles(dc draw.Canvas, cols int, p ...*plot.Plot) {
	tiles := draw.Tiles{
		Rows: (len(p) + cols - 1) / cols, Cols: cols,
		PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter,
	}
	for i, p := range p {
		p.Draw(tiles.At(dc, i%cols, i/cols))
	}
}

// kMeans returns the centers of k clusters of the rows of x, one in each row. It
// uses Lloyd's algorithm from the given number of starting points, and returns
// the centers with the smallest sum of squared distances to the rows.
func kMeans(rnd *rand.Rand, x *mat.Dense, k, starts int) *mat.Dense {
	var best *mat.Dense
	least := math.Inf(1)
	for range starts {
		centers := spread(rnd, x, k)
		prev := math.Inf(1)
		for {
			labels, sum := assign(x, centers)
			if sum >= prev {
				break
			}
			prev = sum
			moveCenters(centers, x, labels)
		}
		if prev < least {
			least, best = prev, centers
		}
	}
	return best
}

// spread returns k rows of x chosen at random by the k-means++ method. The
// probability of choosing a row is proportional to the square of its distance
// from the nearest row that has already been chosen.
func spread(rnd *rand.Rand, x *mat.Dense, k int) *mat.Dense {
	rows, cols := x.Dims()
	centers := mat.NewDense(k, cols, nil)
	centers.SetRow(0, x.RawRowView(rnd.Intn(rows)))
	cum := make([]float64, rows)
	for i := 1; i < k; i++ {
		chosen := centers.Slice(0, i, 0, cols).(*mat.Dense)
		for j := range cum {
			_, d := nearest(chosen, x.RawRowView(j))
			cum[j] = d * d
		}
		floats.CumSum(cum, cum)
		j := sort.SearchFloat64s(cum, (1-rnd.Float64())*cum[rows-1])
		centers.SetRow(i, x.RawRowView(j))
	}
	return centers
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

func slicesToXYs(x, y []float64) plotter.XYs {
	if len(x) != len(y) {
		log.Fatalf("mismatched data lengths %d != %d", len(x), len(y))
	}
	xy := make(plotter.XYs, len(x))
	for i := range x {
		xy[i] = plotter.XY{X: x[i], Y: y[i]}
	}
	return xy
}

// merge is the joining of clusters a and b, where a < b, that are separated by
// height. A cluster is identified by the index of its row if it is a single
// point, or otherwise by the number of points plus the index of its merge.
type merge struct {
	a, b   int
	height float64
}

// averageLinkage returns the merges that join the rows of x into one cluster.
// The closest pair of clusters is joined at each step, where the distance
// between clusters is the mean of the distances between their points.
func averageLinkage(x *mat.Dense) []merge {
	n, _ := x.Dims()
	dist := mat.NewSymDense(2*n-1, nil)
	size := make([]float64, 2*n-1)
	var active []int
	for i := range n {
		size[i] = 1
		for _, j := range active {
			dist.SetSym(i, j, floats.Distance(x.RawRowView(i), x.RawRowView(j), 2))
		}
		active = append(active, i)
	}

	var merges []merge
	for len(active) > 1 {
		m := merge{height: math.Inf(1)}
		for i, a := range active {
			for _, b := range active[i+1:] {
				d := dist.At(a, b)
				if d < m.height {
					m = merge{a: a, b: b, height: d}
				}
			}
		}
		id := n + len(merges)
		size[id] = size[m.a] + size[m.b]
		active = slices.DeleteFunc(active, func(c int) bool { return c == m.a || c == m.b })
		for _, c := range active {
			dist.SetSym(id, c, (size[m.a]*dist.At(m.a, c)+size[m.b]*dist.At(m.b, c))/size[id])
		}
		active = append(active, id)
		merges = append(merges, m)
	}
	return merges
}

// dendrogram returns a plot of merges as a tree. Each cluster that is joined to
// others at a height of at least threshold has its own color, and the merges at
// those heights are blue. Colors are reused if there are many clusters.
func dendrogram(merges []merge, threshold float64) *plot.Plot {
	colors := []color.Color{
		color.RGBA{G: 128, A: 255},
		color.RGBA{R: 255, A: 255},
		color.RGBA{G: 191, B: 191, A: 255},
		color.RGBA{R: 191, B: 191, A: 255},
		color.RGBA{R: 191, G: 191, A: 255},
		color.RGBA{A: 255},
	}
	p := plot.New()
	n := len(merges) + 1
	var drawn, clusters int
	// add draws a cluster, using col if it is not nil, and returns the
	// position of its top.
	var add func(id int, col color.Color) plotter.XY
	add = func(id int, col color.Color) plotter.XY {
		if id < n {
			drawn++
			return plotter.XY{X: float64(drawn - 1)}
		}
		m := merges[id-n]
		if col == nil && m.height < threshold {
			col = colors[clusters%len(colors)]
			clusters++
		}
		a, b := add(m.a, col), add(m.b, col)
		if col == nil {
			col = color.RGBA{B: 255, A: 255}
		}
		l, err := plotter.NewLine(plotter.XYs{a, {X: a.X, Y: m.height}, {X: b.X, Y: m.height}, b})
		if err != nil {
			log.Fatal(err)
		}
		l.LineStyle.Color = col
		p.Add(l)
		return plotter.XY{X: (a.X + b.X) / 2, Y: m.height}
	}
	add(n+len(merges)-1, nil)
	return p
}

// leafPlot returns a plot of the indices of the points in the order that they
// are drawn by dendrogram. The dotted lines are where the first and second halves
// of the points would be divided if each half were its own cluster.
func leafPlot(merges []merge) *plot.Plot {
	idx := leaves(merges)
	n := float64(len(idx))
	p := barPlot(idx, mplBlue, 3)
	for _, xy := range []plotter.XYs{{{X: 0, Y: n / 2}, {X: n, Y: n / 2}}, {{X: n/2 - 0.5, Y: 0}, {X: n/2 - 0.5, Y: n}}} {
		l, err := plotter.NewLine(xy)
		if err != nil {
			log.Fatal(err)
		}
		l.LineStyle.Color = red
		l.LineStyle.Width = 1.5
		l.LineStyle.Dashes = []vg.Length{1.5, 2}
		p.Add(l)
	}
	return p
}

// leaves returns the indices of the points in the order that they are drawn by
// dendrogram.
func leaves(merges []merge) []float64 {
	n := len(merges) + 1
	var idx []float64
	var walk func(id int)
	walk = func(id int) {
		if id < n {
			idx = append(idx, float64(id))
			return
		}
		walk(merges[id-n].a)
		walk(merges[id-n].b)
	}
	walk(n + len(merges) - 1)
	return idx
}

// barPlot returns a plot of the values in v against their indices.
func barPlot(v []float64, col color.Color, width vg.Length) *plot.Plot {
	bars, err := plotter.NewBarChart(plotter.Values(v), width)
	if err != nil {
		log.Fatal(err)
	}
	bars.Color = col
	bars.LineStyle.Width = 0
	p := plot.New()
	p.Add(bars)
	p.X.Min, p.X.Max = -1, float64(len(v)) // Leave room for the bars at the ends.
	return p
}

var mplBlue = color.RGBA{R: 31, G: 119, B: 180, A: 255}
