//go:generate bash -c "rm -f CH01_SEC05_1_PCAGaussian*.png"
//go:generate gd -o CH01_SEC05_1_PCAGaussian.md CH01_SEC05_1_PCAGaussian.go

package main

import (
	"fmt"
	"image/color"
	"log"
	"math"
	"math/rand"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/gonum/stat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	xC := []float64{2, 1}                         // Center of data (mean)
	sig := mat.NewDiagDense(2, []float64{2, 0.5}) // Principal axes

	sin, cos := math.Sincos(math.Pi / 3) // Rotate cloud by pi/3
	r := mat.NewDense(2, 2, []float64{   // Rotation matrix
		cos, -sin,
		sin, cos,
	})

	const nPoints = 10000 // Create 10,000 points
	rnd := rand.New(rand.NewSource(1))
	noise := mat.NewDense(2, nPoints, nil)
	noise.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, noise)
	var x mat.Dense
	x.Product(r, sig, noise)
	x.Apply(func(i, _ int, v float64) float64 { return v + xC[i] }, &x)

	// Compute mean
	xAvg := []float64{
		stat.Mean(x.RawRowView(0), nil),
		stat.Mean(x.RawRowView(1), nil),
	}
	// Mean-subtracted data
	var b mat.Dense
	b.Apply(func(i, _ int, v float64) float64 { return v - xAvg[i] }, &x)

	// Find principal components (SVD)
	b.Scale(1/math.Sqrt(nPoints), &b)
	var svd mat.SVD
	ok := svd.Factorize(&b, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var u mat.Dense
	svd.UTo(&u)
	s := svd.Values(nil)
	fmt.Println("Mean:", xAvg)
	fmt.Println("Standard deviations:", s)

	data := scatter(slicesToXYs(x.RawRowView(0), x.RawRowView(1)), color.Black, 1, draw.CircleGlyph{})
	p := []*plot.Plot{plot.New(), plot.New()}
	for _, p := range p {
		p.Add(plotter.NewGrid(), data)
	}

	// Confidence intervals of 1, 2 and 3 standard deviations
	const steps = 100
	for std := 1.0; std <= 3; std++ {
		circle := mat.NewDense(2, steps+1, nil)
		for j := 0; j <= steps; j++ {
			sin, cos := math.Sincos(2 * math.Pi * float64(j) / steps)
			circle.SetCol(j, []float64{std * cos, std * sin})
		}
		var xStd mat.Dense
		xStd.Product(&u, mat.NewDiagDense(2, s), circle)
		xStd.Apply(func(i, _ int, v float64) float64 { return v + xAvg[i] }, &xStd)
		p[1].Add(line(xStd.RawRowView(0), xStd.RawRowView(1), color.RGBA{R: 255, A: 255}, 2))
	}

	// Plot principal components U[:,0]S[0] and U[:,1]S[1]
	for j, s := range s {
		p[1].Add(line(
			[]float64{xAvg[0], xAvg[0] + u.At(0, j)*s},
			[]float64{xAvg[1], xAvg[1] + u.At(1, j)*s},
			color.RGBA{G: 255, B: 255, A: 255}, 4,
		))
	}

	img := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	tiles := draw.Tiles{Rows: 1, Cols: 2, PadX: 5 * vg.Millimeter, PadLeft: 2 * vg.Millimeter}
	for i, p := range p {
		p.X.Min, p.X.Max = -6, 8
		p.Y.Min, p.Y.Max = -6, 8
		p.Draw(tiles.At(draw.New(img), i, 0))
	}
	show.PNG(img.Image(), "", "")

	/*{md}
	Alternatively, `stat.PC` finds the principal components directly. It takes
	observations as rows and subtracts the mean itself. The variances are divided
	by n-1 rather than n, so the standard deviations are very slightly larger.
	*/
	var pc stat.PC
	ok = pc.PrincipalComponents(x.T(), nil)
	if !ok {
		log.Fatal("failed to find principal components")
	}
	vars := pc.VarsTo(nil)
	fmt.Println("Standard deviations:", math.Sqrt(vars[0]), math.Sqrt(vars[1]))
}

/*{md}
The code below is helper code only.
*/

func scatter(xy plotter.XYs, col color.Color, radius vg.Length, glyph draw.GlyphDrawer) *plotter.Scatter {
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: radius, Shape: glyph}
	return s
}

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
