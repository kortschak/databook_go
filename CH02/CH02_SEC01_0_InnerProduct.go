//go:generate bash -c "rm -f CH02_SEC01_0_InnerProduct*.png"
//go:generate gd -o CH02_SEC01_0_InnerProduct.md CH02_SEC01_0_InnerProduct.go

package main

import (
	"image/color"
	"log"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/interp"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	f := []float64{0, 0, .1, .2, .25, .2, .25, .3, .35, .43, .45, .5, .55, .5, .4, .425, .45, .425, .4, .35, .3, .25, .225, .2, .1, 0, 0}
	g := []float64{0, 0, .025, .1, .2, .175, .2, .25, .25, .3, .32, .35, .375, .325, .3, .275, .275, .25, .225, .225, .2, .175, .15, .15, .05, 0, 0}
	floats.AddConst(-0.025, g)

	n := len(f)
	x := floats.Span(make([]float64, n), 0.1, 0.1*float64(n))
	xf := floats.Span(make([]float64, 10*(n-1)), 0.1, 0.1*float64(n)-0.01)

	ff := cubicInterp(xf, x, f)
	gf := cubicInterp(xf, x, g)

	p := plot.New()
	m := len(xf)
	p.Add(
		line(xf[10:m-10], ff[10:m-10], color.RGBA{A: 255}),
		scatter(x[1:n-2], f[1:n-2], color.RGBA{B: 255, A: 255}, draw.CircleGlyph{}),
		line(xf[10:m-10], gf[10:m-10], color.RGBA{A: 255}),
		scatter(x[1:n-2], g[1:n-2], color.RGBA{R: 255, A: 255}, draw.CircleGlyph{}),
	)

	c := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// cubicInterp returns the values at xf of the not-a-knot cubic spline through
// the points in x and y. This is the spline used by SciPy's interp1d.
func cubicInterp(xf, x, y []float64) []float64 {
	var spline interp.NotAKnotCubic
	err := spline.Fit(x, y)
	if err != nil {
		log.Fatal(err)
	}
	yf := make([]float64, len(xf))
	for i, v := range xf {
		yf[i] = spline.Predict(v)
	}
	return yf
}

func line(x, y []float64, col color.Color) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	return l
}

func scatter(x, y []float64, col color.Color, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle.Color = col
	s.GlyphStyle.Shape = glyph
	return s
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
