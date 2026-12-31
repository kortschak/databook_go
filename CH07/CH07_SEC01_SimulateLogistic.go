//go:generate bash -c "rm -f CH07_SEC01_SimulateLogistic*.png"
//go:generate gd -o CH07_SEC01_SimulateLogistic.md CH07_SEC01_SimulateLogistic.go

package main

import (
	"image"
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
		startval = 1
		endval   = 4
		step     = 0.00025
		nIter    = 1000
		nPlot    = 100
	)
	logistic := func(x, r float64) float64 { return r * x * (1 - x) }

	var xvals plotter.XYs
	for i := range int((endval - startval) / step) {
		r := startval + float64(i)*step
		x := 0.5
		var xss float64
		for j := range nIter {
			x = logistic(x, r)
			if j == nIter-nPlot {
				xss = x
			}
			if j > nIter-nPlot {
				xvals = append(xvals, plotter.XY{X: x, Y: r})
				if math.Abs(x-xss) < 0.001 { // Stop when x is back where it was.
					break
				}
			}
		}
	}

	show.PNG(bifurcation(xvals, startval, endval), "", "")
	show.PNG(bifurcation(xvals, 3.45, endval), "", "")
}

/*{md}
The code below is helper code only.
*/

// bifurcation shows the points in xvals that have a y value between rmin and rmax,
// with y increasing down the page.
func bifurcation(xvals plotter.XYs, rmin, rmax float64) image.Image {
	var visible plotter.XYs
	for _, pt := range xvals {
		if rmin <= pt.Y && pt.Y <= rmax {
			visible = append(visible, pt)
		}
	}
	s, err := plotter.NewScatter(visible)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: color.Black, Radius: vg.Points(0.15), Shape: draw.BoxGlyph{}}

	p := plot.New()
	p.X.Label.Text = "x"
	p.Y.Label.Text = "r"
	p.Add(s)
	p.X.Min, p.X.Max = 0, 1
	p.Y.Min, p.Y.Max = rmin, rmax
	p.Y.Scale = plot.InvertedScale{Normalizer: plot.LinearScale{}}
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}
