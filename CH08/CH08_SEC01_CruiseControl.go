//go:generate bash -c "rm -f CH08_SEC01_CruiseControl*.png"
//go:generate gd -o CH08_SEC01_CruiseControl.md CH08_SEC01_CruiseControl.go

package main

import (
	"image/color"
	"log"
	"math"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const (
		dt    = 0.01
		steps = 1000

		reference = 60.0 // reference speed

		aModel = 1.0 // y = aModel*u
		aTrue  = 0.5 // y = aTrue*u

		K = 50.0 // control gain, u=K(wr-y)
	)

	t := make([]float64, steps)
	wr := make([]float64, steps)
	d := make([]float64, steps)
	yOL := make([]float64, steps)
	yCL := make([]float64, steps)
	for i := range t {
		t[i] = float64(i) * dt
		wr[i] = reference
		d[i] = 10 * math.Sin(math.Pi*t[i]) // disturbance

		uOL := wr[i] / aModel     // Open-loop u based on model
		yOL[i] = aTrue*uOL + d[i] // Open-loop response

		yCL[i] = aTrue*K/(1+aTrue*K)*wr[i] + d[i]/(1+aTrue*K)
	}

	p := plot.New()
	p.X.Label.Text = "Time"
	p.Y.Label.Text = "Speed"
	l := plot.NewLegend()
	l.Top = true
	for _, s := range []struct {
		name   string
		y      []float64
		col    color.Color
		width  vg.Length
		dashes []vg.Length
	}{
		{name: "Reference", y: wr, col: color.Black, width: 2},
		{name: "Disturbance", y: d, col: color.Black, width: 1.5, dashes: []vg.Length{6, 3}},
		{name: "Open Loop", y: yOL, col: color.RGBA{R: 255, A: 255}, width: 1.5},
		{name: "Closed Loop", y: yCL, col: color.RGBA{B: 255, A: 255}, width: 1.5},
	} {
		y := line(t, s.y, s.col, s.width)
		y.LineStyle.Dashes = s.dashes
		p.Add(y)
		l.Add(s.name, y)
	}

	img := vgimg.New(20*vg.Centimeter, 12*vg.Centimeter)
	dc := draw.New(img)
	l.Draw(dc)
	r := l.Rectangle(dc)
	p.Draw(draw.Crop(dc, 0, r.Min.X-r.Max.X-5*vg.Millimeter, 0, 0)) // Make space for the legend.
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

func line(x, y []float64, col color.Color, width vg.Length) *plotter.Line {
	l, err := plotter.NewLine(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	l.LineStyle.Width = width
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
