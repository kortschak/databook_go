//go:generate bash -c "rm -f CH03_SEC05_1_RobustRegression*.png"
//go:generate gd -o CH03_SEC05_1_RobustRegression.md CH03_SEC05_1_RobustRegression.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"sort"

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
	rnd := rand.New(rand.NewSource(1))
	x := make([]float64, 25)
	for i := range x {
		x[i] = 4 * (rnd.Float64() - 0.5) // Random data from [-2,2]
	}
	sort.Float64s(x)
	b := make([]float64, len(x))
	for i, v := range x {
		b[i] = 0.9*v + 0.1*rnd.NormFloat64() // Line y = 0.9x with noise
	}
	aTrue := slope(x, b) // Least-squares slope (no outliers)

	last := len(b) - 1
	b[last] = -5.5          // Introduce outlier
	aCorrupt := slope(x, b) // New slope

	// L1 optimization to reject outlier
	problem := optimize.Problem{
		Func: func(a []float64) float64 {
			var sum float64
			for i, v := range x {
				sum += math.Abs(a[0]*v - b[i])
			}
			return sum
		},
	}
	// Initialize to L2 solution. Use a method that does not need the gradient,
	// since the L1 norm is not smooth.
	res, err := optimize.Minimize(problem, []float64{aCorrupt}, nil, &optimize.NelderMead{})
	if err != nil {
		log.Fatal(err)
	}
	aL1 := res.X[0] // aL1 is robust

	fmt.Printf("L2 without outlier: %.3f\n", aTrue)
	fmt.Printf("L2 with outlier:    %.3f\n", aCorrupt)
	fmt.Printf("L1 with outlier:    %.3f\n", aL1)

	p := plot.New()
	p.Legend.Top = true
	p.Legend.Left = true
	for _, fit := range []struct {
		name  string
		slope float64
		col   color.Color
	}{
		{"L2 without outlier", aTrue, color.RGBA{A: 255}},
		{"L2 with outlier", aCorrupt, color.RGBA{R: 255, A: 255}},
		{"L1 with outlier", aL1, color.RGBA{B: 255, A: 255}},
	} {
		l := line([]float64{-2, 2}, []float64{-2 * fit.slope, 2 * fit.slope}, fit.col)
		l.LineStyle.Dashes = []vg.Length{4, 2}
		p.Add(l)
		p.Legend.Add(fit.name, l)
	}
	p.Add(
		scatter(x[:last], b[:last], color.RGBA{B: 255, A: 255}, draw.CircleGlyph{}), // Data
		scatter(x[last:], b[last:], color.RGBA{R: 255, A: 255}, draw.CircleGlyph{}), // Outlier
	)

	c := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// slope returns the least-squares slope of the line through the origin that
// best fits the points in x and y.
func slope(x, y []float64) float64 {
	return floats.Dot(x, y) / floats.Dot(x, x)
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
