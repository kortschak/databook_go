//go:generate bash -c "rm -f CH05_SEC04_1_Dendrogram*.png"
//go:generate gd -o CH05_SEC04_1_Dendrogram.md CH05_SEC04_1_Dendrogram.go

package main

import (
	"image"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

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
	rnd := rand.New(rand.NewSource(2))

	// Random ellipse 1 centered at (0,0)
	a := ellipse(rnd, n1+n2, plotter.XY{}, plotter.XY{X: 1, Y: 0.5})
	// Random ellipse 2 centered at (1,-2), rotated by pi/4
	b := rotated(ellipse(rnd, n1+n2, plotter.XY{X: 1, Y: -2}, plotter.XY{X: 1, Y: 0.2}), math.Pi/4)

	p := plot.New()
	p.Add(scatter(a[:n1], red, 2.5, draw.CircleGlyph{}), scatter(b[:n1], blue, 2.5, draw.CircleGlyph{}))
	img := vgimg.New(16*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")

	/*{md}
	Gonum does not provide hierarchical clustering or plots of dendrograms, so they
	are in the helper code below. The closest pair of clusters is joined until only
	one is left, using the mean distance between their points.

	Clusters that are joined at or above the threshold, which is a fraction of the
	greatest height, have different colors.
	*/

	merges := averageLinkage(stack(b[:50], a[:50]))
	top := merges[len(merges)-1].height
	show.PNG(treeImage(dendrogram(merges, 0.85*top)), "", "Threshold 0.85")

	img = vgimg.New(18*vg.Centimeter, 16*vg.Centimeter)
	leafPlot(merges).Draw(draw.New(img))
	show.PNG(img.Image(), "", "Indices of the points in the order that they are in the dendrogram. The first half are from the rotated ellipse.")

	show.PNG(treeImage(dendrogram(merges, 0.25*top)), "", "Threshold 0.25")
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

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

var (
	red  = color.RGBA{R: 255, A: 255}
	blue = color.RGBA{B: 255, A: 255}
)

// stack returns a matrix with a row for each point in a and then in b.
func stack(a, b plotter.XYs) *mat.Dense {
	dst := mat.NewDense(len(a)+len(b), 2, nil)
	for i, p := range slices.Concat(a, b) {
		dst.SetRow(i, []float64{p.X, p.Y})
	}
	return dst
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

// treeImage returns p drawn without axes.
func treeImage(p *plot.Plot) image.Image {
	p.HideAxes()
	img := vgimg.New(18*vg.Centimeter, 16*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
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
