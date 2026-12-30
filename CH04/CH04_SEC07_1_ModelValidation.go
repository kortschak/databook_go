//go:generate bash -c "rm -f CH04_SEC07_1_ModelValidation*.png"
//go:generate gd -o CH04_SEC07_1_ModelValidation.md CH04_SEC07_1_ModelValidation.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"
	"slices"
	"sort"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/integrate"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const n = 10000
	rnd := rand.New(rand.NewSource(1))
	x1 := make([]float64, n)
	x2 := make([]float64, n)
	x3 := make([]float64, n)
	x4 := make([]float64, n)
	x5 := make([]float64, n)
	for i := range x1 {
		x1[i] = rnd.NormFloat64()         // "truth" model (data)
		x2[i] = 0.8*rnd.NormFloat64() + 1 // model 1
		x3[i] = 0.5*rnd.NormFloat64() - 1 // model 2 components
		x4[i] = 0.7*rnd.NormFloat64() - 3
		x5[i] = 5*rnd.Float64() - 0.5 // model 3
	}

	x := floats.Span(make([]float64, 1201), -6, 6)             // range for data
	edges := floats.Span(make([]float64, 1202), -6.005, 6.005) // each x is the center of a bin

	// Generate PDFs
	f := histogram(edges, x1)
	g1 := histogram(edges, x2)
	g2 := histogram(edges, x3)
	floats.AddScaled(g2, 0.3, histogram(edges, x4))
	g3 := histogram(edges, x5)
	for _, pdf := range [][]float64{f, g1, g2, g3} {
		floats.AddConst(0.01, pdf)
		floats.Scale(1/integrate.Trapezoidal(x, pdf), pdf) // normalize data
	}

	p := plot.New()
	p.Legend.Top = true
	for _, pdf := range []struct {
		name string
		y    []float64
		col  color.Color
	}{
		{"f", f, color.RGBA{R: 31, G: 119, B: 180, A: 255}},
		{"g1", g1, color.RGBA{R: 255, G: 127, B: 14, A: 255}},
		{"g2", g2, color.RGBA{R: 44, G: 160, B: 44, A: 255}},
		{"g3", g3, color.RGBA{R: 214, G: 39, B: 40, A: 255}},
	} {
		l := line(x, pdf.y, pdf.col)
		p.Add(l)
		p.Legend.Add(pdf.name, l)
	}
	c := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")

	// KL divergence
	fmt.Printf("I(f,g1) = %.4f\n", divergence(x, f, g1))
	fmt.Printf("I(f,g2) = %.4f\n", divergence(x, f, g2))
	fmt.Printf("I(f,g3) = %.4f\n", divergence(x, f, g3))
}

/*{md}
The code below is helper code only.
*/

// histogram returns the number of values in x between each pair of edges. Unlike
// stat.Histogram, but like NumPy's, it ignores values outside the edges.
func histogram(edges, x []float64) []float64 {
	x = slices.Sorted(slices.Values(x))
	lo := sort.SearchFloat64s(x, edges[0])
	hi := sort.SearchFloat64s(x, edges[len(edges)-1])
	return stat.Histogram(nil, edges, x[lo:hi], nil)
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

// divergence returns the Kullback-Leibler divergence of g from f, which hold the
// values of probability density functions at x.
func divergence(x, f, g []float64) float64 {
	integrand := make([]float64, len(x))
	for i := range x {
		integrand[i] = f[i] * math.Log(f[i]/g[i])
	}
	return integrate.Trapezoidal(x, integrand)
}
