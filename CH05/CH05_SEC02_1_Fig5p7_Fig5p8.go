//go:generate bash -c "rm -f CH05_SEC02_1_Fig5p7_Fig5p8*.png"
//go:generate gd -o CH05_SEC02_1_Fig5p7_Fig5p8.md CH05_SEC02_1_Fig5p7_Fig5p8.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	rnd := rand.New(rand.NewSource(1))
	n := 100 // Training set size

	// Random ellipse centered at (-2,0)
	a := ellipse(rnd, n, plotter.XY{X: -2}, plotter.XY{X: 1, Y: 0.5})
	// Random ellipse centered at (1,0)
	b := ellipse(rnd, n, plotter.XY{X: 1}, plotter.XY{X: 2, Y: 0.5})
	// Random ellipse centered at (2,-2), rotated by pi/4
	c := rotated(ellipse(rnd, n, plotter.XY{X: 2, Y: -2}, plotter.XY{X: 1, Y: 0.2}), math.Pi/4)

	gray := color.Gray{Y: 204}
	var plots []*plot.Plot
	for _, left := range []plotter.XYs{a, b} {
		for _, labeled := range []int{0, 30} { // Number of points shown with their class
			p := plot.New()
			p.Add(
				scatter(slices.Concat(left[:n-labeled], c[:n-labeled]), gray, 4, outlined{}),
				scatter(left[n-labeled:], green, 4, outlined{}),
				scatter(c[n-labeled:], magenta, 4, outlined{}),
			)
			p.X.Min, p.X.Max = -6, 6
			p.Y.Min, p.Y.Max = -2, 2
			plots = append(plots, p)
		}
	}
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 2, plots...)
	show.PNG(img.Image(), "", "")

	n = 300 // Training set size
	plots = []*plot.Plot{plot.New(), plot.New()}
	plots[0].Add(
		scatter(parabola(rnd, n, -1.5, -7, 1), green, 4, outlined{}),
		scatter(parabola(rnd, n, 1.5, 7, -1), magenta, 4, outlined{}),
	)
	plots[0].X.Min, plots[0].X.Max = -6, 6
	plots[0].Y.Min, plots[0].Y.Max = -12, 12
	plots[1].Add(
		scatter(ring(rnd, n, 7), green, 4, outlined{}),
		scatter(ellipse(rnd, n, plotter.XY{}, plotter.XY{X: 1, Y: 1}), magenta, 4, outlined{}),
	)
	plots[1].X.Min, plots[1].X.Max = -10, 10
	plots[1].Y.Min, plots[1].Y.Max = -10, 10
	img = vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	drawTiles(draw.New(img), 1, plots...)
	show.PNG(img.Image(), "", "")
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
	green   = color.RGBA{G: 255, B: 51, A: 255}
	magenta = color.RGBA{R: 230, B: 255, A: 255}
)

// outlined is a glyph that is a filled circle with a black edge.
type outlined struct{}

var _ draw.GlyphDrawer = outlined{}

func (outlined) DrawGlyph(c *draw.Canvas, sty draw.GlyphStyle, pt vg.Point) {
	c.SetColor(sty.Color)
	draw.CircleGlyph{}.DrawGlyph(c, sty, pt)
	sty.Color = color.Black
	draw.RingGlyph{}.DrawGlyph(c, sty, pt)
}

// parabola returns n points scattered about a parabola with its turning point at
// x, y. It opens upwards if sign is one and downwards if it is minus one.
func parabola(rnd *rand.Rand, n int, x, y, sign float64) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		dx := 1.5 * rnd.NormFloat64()
		xy[i] = plotter.XY{X: x + dx, Y: y + sign*dx*dx + 1.2*rnd.NormFloat64()}
	}
	return xy
}

// ring returns n points scattered about a circle with the given radius.
func ring(rnd *rand.Rand, n int, radius float64) plotter.XYs {
	xy := make(plotter.XYs, n)
	for i := range xy {
		r := radius + rnd.NormFloat64()
		sin, cos := math.Sincos(2 * math.Pi * rnd.NormFloat64())
		xy[i] = plotter.XY{X: r * cos, Y: r * sin}
	}
	return xy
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
