//go:generate bash -c "rm -f CH01_SEC07_1*.jpeg CH01_SEC07_1*.png"
//go:generate gd -o CH01_SEC07_1.md CH01_SEC07_1.go

package main

import (
	"image"
	"image/color"
	"log"
	"math"
	"math/rand"
	"strconv"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const n = 600
	t := make([]float64, n)
	for i := range t {
		t[i] = -3 + float64(i)*0.01
	}

	uTrue := mat.NewDense(n, 2, nil)
	vTrue := mat.NewDense(n, 2, nil)
	for i, t := range t {
		uTrue.SetRow(i, []float64{math.Cos(17*t) * math.Exp(-t*t), math.Sin(11 * t)})
		vTrue.SetRow(i, []float64{math.Sin(5*t) * math.Exp(-t*t), math.Cos(13 * t)})
	}
	sTrue := mat.NewDiagDense(2, []float64{2, 0.5})

	var x mat.Dense
	x.Product(uTrue, sTrue, vTrue.T())
	show.JPEG(scaledGray(&x), nil, "", "Original")

	const sigma = 1
	rnd := rand.New(rand.NewSource(1))
	var xNoisy mat.Dense
	xNoisy.Apply(func(_, _ int, v float64) float64 { return v + sigma*rnd.NormFloat64() }, &x)
	show.JPEG(scaledGray(&xNoisy), nil, "", "Noisy")

	var svd mat.SVD
	ok := svd.Factorize(&xNoisy, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	var u, v mat.Dense
	svd.UTo(&u)
	svd.VTo(&v)
	s := svd.Values(nil)

	cutoff := (4 / math.Sqrt(3)) * math.Sqrt(n) * sigma              // Hard threshold
	r := floats.Count(func(s float64) bool { return s > cutoff }, s) // Keep modes w/ sig > cutoff
	show.JPEG(scaledGray(approx(&u, s, &v, r)), nil, "", "Truncated at the hard threshold")

	cdS := floats.CumSum(make([]float64, n), s) // Cumulative energy
	floats.Scale(1/floats.Sum(s), cdS)
	r90 := floats.Count(func(e float64) bool { return e <= 0.9 }, cdS) + 1 // Find r to capture 90% energy
	show.JPEG(scaledGray(approx(&u, s, &v, r90)), nil, "", "Truncated at 90% of the energy")

	// Plot singular values
	mode := indices(n)
	black := color.RGBA{A: 255}
	red := color.RGBA{R: 255, A: 255}
	blue := color.RGBA{B: 255, A: 255}
	spectrum := func() *plot.Plot {
		p := plot.New()
		p.Y.Scale = plot.LogScale{}
		p.Add(
			plotter.NewGrid(),
			line(mode, s, black), dots(mode, s, black), dots(mode[:r], s[:r], red),
			dashed([]float64{-20, n + 20}, []float64{cutoff, cutoff}, red),
		)
		return p
	}

	p := spectrum()
	p.Add(dashed([]float64{-5, 95, 95, -5, -5}, []float64{20, 20, 220, 220, 20}, black))
	p.X.Min, p.X.Max = -10, 610
	p.Y.Min, p.Y.Max = 0.003, 300
	p.Y.Tick.Marker = plot.LogTicks{Prec: -1}
	show.PNG(render(p), "", "Singular values")

	p = spectrum()
	p.X.Min, p.X.Max = -5, 100
	p.Y.Min, p.Y.Max = 20, 200
	p.Y.Tick.Marker = ticks(20, 30, 40, 60, 100, 200)
	show.PNG(render(p), "", "Singular values in the box above")

	p = plot.New()
	p.Add(
		plotter.NewGrid(),
		line(mode, cdS, black), dots(mode, cdS, black),
		dots(mode[:r90], cdS[:r90], blue), dots(mode[:r], cdS[:r], red),
		dashed([]float64{mode[r90-1], mode[r90-1], -10}, []float64{0, 0.9, 0.9}, blue),
	)
	p.X.Min, p.X.Max = -10, 610
	p.Y.Min = 0
	p.X.Tick.Marker = ticks(0, 300, mode[r90-1], 600)
	p.Y.Tick.Marker = ticks(0, 0.5, 0.9, 1)
	show.PNG(render(p), "", "Cumulative energy")
}

/*{md}
The code below is helper code only.
*/

// scaledGray returns a as a gray scale image covering its full range.
func scaledGray(a mat.Matrix) image.Image {
	return scaled(grayImage(a, mat.Min(a), mat.Max(a)), 600)
}

// grayImage returns a rendered as an image with min shown as black and max as
// white. Values outside this range are clamped.
func grayImage(a mat.Matrix, min, max float64) image.Image {
	r, c := a.Dims()
	img := image.NewGray(image.Rect(0, 0, c, r))
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			v := 255 * (a.At(i, j) - min) / (max - min)
			img.SetGray(j, i, color.Gray{Y: uint8(math.Min(math.Max(0, v), 255))})
		}
	}
	return img
}

func scaled(img image.Image, max int) image.Image {
	rect := img.Bounds()
	dx, dy := rect.Dx(), rect.Dy()
	switch {
	case dx < dy:
		dx, dy = dx*max/dy, max
	case dy < dx:
		dx, dy = max, dy*max/dx
	default:
		dx, dy = max, max
	}
	scaled := image.NewRGBA(image.Rect(0, 0, dx, dy))
	drawimg.NearestNeighbor.Scale(scaled, scaled.Bounds(), img, rect, drawimg.Over, nil)
	return scaled
}

// approx returns the product of the first n columns of u, values of s and
// columns of v transposed.
func approx(u *mat.Dense, s []float64, v *mat.Dense, n int) *mat.Dense {
	rows, _ := u.Dims()
	cols, _ := v.Dims()
	var dst mat.Dense
	dst.Product(u.Slice(0, rows, 0, n), mat.NewDiagDense(n, s[:n]), v.Slice(0, cols, 0, n).T())
	return &dst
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

// dots returns circles at y against x. Points that are not above zero are left
// out since they cannot be shown on a log scale.
func dots(x, y []float64, col color.Color) *plotter.Scatter {
	var xy plotter.XYs
	for i, pt := range slicesToXYs(x, y) {
		if y[i] > 0 {
			xy = append(xy, pt)
		}
	}
	s, err := plotter.NewScatter(xy)
	if err != nil {
		log.Fatal(err)
	}
	s.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 2, Shape: draw.CircleGlyph{}}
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

func dashed(x, y []float64, col color.Color) *plotter.Line {
	l := line(x, y, col)
	l.LineStyle.Dashes = []vg.Length{6, 3}
	return l
}

func render(p *plot.Plot) image.Image {
	img := vgimg.New(14*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}

// ticks returns labeled ticks at the given values.
func ticks(at ...float64) plot.ConstantTicks {
	t := make(plot.ConstantTicks, len(at))
	for i, v := range at {
		t[i] = plot.Tick{Value: v, Label: strconv.FormatFloat(v, 'g', -1, 64)}
	}
	return t
}
