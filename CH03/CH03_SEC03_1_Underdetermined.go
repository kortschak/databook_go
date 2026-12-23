//go:generate bash -c "rm -f CH03_SEC03_1_Underdetermined*.png"
//go:generate gd -o CH03_SEC03_1_Underdetermined.md CH03_SEC03_1_Underdetermined.go

package main

import (
	"image/color"
	"log"
	"math"
	"math/rand"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/optimize/convex/lp"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	// Solve y = Theta * s for "s"
	n := 1000 // dimension of s
	p := 200  // number of measurements, dim(y)
	rnd := rand.New(rand.NewSource(1))
	theta := mat.NewDense(p, n, nil)
	theta.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, theta)
	y := make([]float64, p)
	for i := range y {
		y[i] = rnd.NormFloat64()
	}

	/*{md}
	The Python code uses a general purpose optimizer to find the solution with the
	smallest L1 norm. This is a linear program, so here it is solved exactly with
	the simplex method. At most `p` elements of the solution are not zero.
	*/

	sL1 := minL1(theta, y) // L1 minimum norm solution
	sL2 := minL2(theta, y) // L2 minimum norm solution

	blue := color.RGBA{B: 255, A: 255}
	red := color.RGBA{R: 255, A: 255}
	plots := [][]*plot.Plot{
		{valuePlot("L1", sL1, blue), valuePlot("L2", sL2, red)},
		{histogram(sL1, blue), histogram(sL2, red)},
	}
	img := vgimg.New(18*vg.Centimeter, 18*vg.Centimeter)
	tiles := draw.Tiles{Rows: 2, Cols: 2, PadX: 5 * vg.Millimeter, PadY: 5 * vg.Millimeter}
	for i, row := range plot.Align(plots, tiles, draw.New(img)) {
		for j, c := range row {
			plots[i][j].Draw(c)
		}
	}
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// minL1 returns the s with the smallest L1 norm that satisfies theta*s = y.
//
// The problem is solved as a linear program by writing s as the difference of
// two vectors with no negative elements and minimizing the sum of both.
func minL1(theta *mat.Dense, y []float64) []float64 {
	_, n := theta.Dims()
	var neg, a mat.Dense
	neg.Scale(-1, theta)
	a.Augment(theta, &neg)
	c := make([]float64, 2*n)
	floats.AddConst(1, c)
	_, parts, err := lp.Simplex(c, &a, y, 1e-10, nil)
	if err != nil {
		log.Fatal(err)
	}
	return floats.SubTo(make([]float64, n), parts[:n], parts[n:])
}

// minL2 returns the s with the smallest L2 norm that satisfies theta*s = y.
func minL2(theta *mat.Dense, y []float64) []float64 {
	var s mat.VecDense
	err := s.SolveVec(theta, mat.NewVecDense(len(y), y))
	if err != nil {
		log.Fatal(err)
	}
	return s.RawVector().Data
}

func valuePlot(title string, s []float64, col color.Color) *plot.Plot {
	p := plot.New()
	p.Title.Text = title
	p.Add(line(indices(len(s)), s, col))
	p.Y.Min, p.Y.Max = -0.2, 0.2
	return p
}

// indices returns the integers from zero up to n as floating point values.
func indices(n int) []float64 {
	x := make([]float64, n)
	for i := range x {
		x[i] = float64(i)
	}
	return x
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

// histogram returns a plot of the distribution of the values in s that are
// between -0.105 and 0.105.
func histogram(s []float64, col color.Color) *plot.Plot {
	const (
		min   = -0.105
		width = 0.01
	)
	bins := make([]plotter.HistogramBin, 21)
	for i := range bins {
		bins[i].Min = min + width*float64(i)
		bins[i].Max = bins[i].Min + width
	}
	for _, v := range s {
		i := int(math.Floor((v - min) / width))
		if 0 <= i && i < len(bins) {
			bins[i].Weight++
		}
	}
	p := plot.New()
	p.Add(&plotter.Histogram{Bins: bins, Width: width, FillColor: col, LineStyle: plotter.DefaultLineStyle})
	return p
}
