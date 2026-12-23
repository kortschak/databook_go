//go:generate bash -c "rm -f CH02_SEC01_2_Gibbs_[0-9]*.png"
//go:generate gd -o CH02_SEC01_2_Gibbs.md CH02_SEC01_2_Gibbs.go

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
	// Define domain
	dx := 0.01
	l := 2 * math.Pi
	n := int(math.Ceil(l/dx)) + 1
	x := floats.Span(make([]float64, n), 0, float64(n-1)*dx)
	nQuart := n / 4

	// Define square wave
	f := make([]float64, n)
	floats.AddConst(1, f[nQuart:3*nQuart])

	// Compute Fourier series
	fFS := make([]float64, n)
	floats.AddConst(floats.Sum(f)*dx/l, fFS)
	for k := 1; k <= 100; k++ {
		addHarmonic(fFS, f, x, k, dx, l)
	}

	p := plot.New()
	p.Add(
		line(x, f, color.RGBA{A: 255}),
		line(x, fFS, color.RGBA{R: 255, A: 255}),
	)
	c := vgimg.New(15*vg.Centimeter, 15*vg.Centimeter)
	p.Draw(draw.New(c))
	show.PNG(c.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// addHarmonic adds the kth harmonic of the Fourier series of f to fFS. The
// values in x are spaced by dx and cover a domain of length l.
func addHarmonic(fFS, f, x []float64, k int, dx, l float64) {
	ct := make([]float64, len(x))
	st := make([]float64, len(x))
	for i, v := range x {
		st[i], ct[i] = math.Sincos(2 * math.Pi * float64(k) * v / l)
	}
	ak := floats.Dot(f, ct) * dx * 2 / l
	bk := floats.Dot(f, st) * dx * 2 / l
	floats.AddScaled(fFS, ak, ct)
	floats.AddScaled(fFS, bk, st)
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
