//go:generate bash -c "rm -f CH02_SEC05_HAAR*.png"
//go:generate gd -o CH02_SEC05_HAAR.md CH02_SEC05_HAAR.go

package main

import (
	"image/color"
	"log"
	"math"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	n := 1000
	x := floats.Span(make([]float64, n), 0, 1-1/float64(n))
	n2 := n / 2
	n4 := n / 4

	f10 := make([]float64, n)
	floats.AddConst(1, f10[:n2])
	floats.AddConst(-1, f10[n2:])

	f21 := make([]float64, n)
	floats.AddConst(math.Sqrt2, f21[:n4])
	floats.AddConst(-math.Sqrt2, f21[n4:n2])

	f22 := make([]float64, n)
	floats.AddConst(math.Sqrt2, f22[n2:n2+n4])
	floats.AddConst(-math.Sqrt2, f22[n2+n4:])

	// Extend the functions with zeros on either side
	x = append([]float64{-1, 0}, append(x, 1, 2)...)
	var p [][]*plot.Plot
	for _, f := range [][]float64{f10, f21, f22} {
		f = append([]float64{0, 0}, append(f, 0, 0)...)
		pf := plot.New()
		pf.Add(line(x, f, color.RGBA{A: 255}))
		pf.X.Min, pf.X.Max = -0.2, 1.2
		pf.Y.Min, pf.Y.Max = -1.75, 1.75
		p = append(p, []*plot.Plot{pf})
	}

	img := vgimg.New(18*vg.Centimeter, 15*vg.Centimeter)
	canvases := plot.Align(p, draw.Tiles{Rows: 3, Cols: 1}, draw.New(img))
	for i, c := range canvases {
		p[i][0].Draw(c[0])
	}
	show.PNG(img.Image(), "", "")

	// Mexican hat wavelet
	x = floats.Span(make([]float64, 10000), -5, 5-0.001)
	fMexHat := make([]float64, len(x))
	for i, v := range x {
		fMexHat[i] = (1 - v*v) * math.Exp(-v*v/2)
	}
	hat := plot.New()
	hat.Add(line(x, fMexHat, color.RGBA{A: 255}))
	c := vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	hat.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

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
