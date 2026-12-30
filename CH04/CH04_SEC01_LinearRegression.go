//go:generate bash -c "rm -f CH04_SEC01_LinearRegression*.png"
//go:generate gd -o CH04_SEC01_LinearRegression.md CH04_SEC01_LinearRegression.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"math"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/optimize"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// The data
	x := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	y := []float64{0.2, 0.5, 0.3, 3.5, 1.0, 1.5, 1.8, 2.0, 2.3, 2.2} // The fourth value is an outlier
	show.PNG(fitPlot(x, y, func(format string, args ...any) {
		fmt.Printf(format, args...)
	}), "", "")

	y[3] = 0.7 // Remove the outlier
	show.PNG(fitPlot(x, y, func(format string, args ...any) {
		fmt.Printf(format, args...)
	}), "", "")
}

/*{md}
The code below is helper code only.
*/

// fitPlot fits lines to the points in x and y by minimizing each of three
// measures of the error, and returns the results.
func fitPlot(x, y []float64, printf func(format string, args ...any)) image.Image {
	p := plot.New()
	p.Legend.Top = true
	p.Legend.Left = true
	for _, fit := range []struct {
		name   string
		norm   func(resid []float64) float64
		width  vg.Length
		dashes []vg.Length
	}{
		{"E_∞", maxError, 0.5, nil},
		{"E_1", sumError, 1.5, []vg.Length{4, 2}},
		{"E_2", squareError, 1.5, nil},
	} {
		slope, intercept, e := fitLine(fit.norm, x, y)
		printf("%s: y = %.4f*x %+.4f, error %.6f\n", fit.name, slope, intercept, e)

		l := line([]float64{0, 11}, []float64{intercept, 11*slope + intercept}, color.Black)
		l.LineStyle.Width = fit.width
		l.LineStyle.Dashes = fit.dashes
		p.Add(l)
		p.Legend.Add(fit.name, l)
	}
	points, err := plotter.NewScatter(slicesToXYs(x, y))
	if err != nil {
		log.Fatal(err)
	}
	points.GlyphStyle = draw.GlyphStyle{Color: color.RGBA{R: 255, A: 255}, Radius: 3, Shape: draw.CircleGlyph{}}
	p.Add(points)
	p.Y.Min, p.Y.Max = 0, 4

	c := vgimg.New(18*vg.Centimeter, 12*vg.Centimeter)
	p.Draw(draw.New(c))
	return c.Image()
}

func maxError(resid []float64) float64    { return floats.Norm(resid, math.Inf(1)) }
func sumError(resid []float64) float64    { return floats.Norm(resid, 1) }
func squareError(resid []float64) float64 { return floats.Dot(resid, resid) }

// fitLine returns the line that minimizes norm for the differences between the
// line and y, and the value of norm for that line. It uses the Nelder-Mead
// method, as SciPy's fmin does, since the first two norms are not smooth.
func fitLine(norm func(resid []float64) float64, x, y []float64) (slope, intercept, e float64) {
	resid := make([]float64, len(x))
	problem := optimize.Problem{
		Func: func(p []float64) float64 {
			for i := range x {
				resid[i] = p[0]*x[i] + p[1] - y[i]
			}
			return norm(resid)
		},
	}
	res, err := optimize.Minimize(problem, []float64{1, 1}, nil, &optimize.NelderMead{})
	if err != nil {
		log.Fatal(err)
	}
	return res.X[0], res.X[1], res.F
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
