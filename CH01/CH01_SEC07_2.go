//go:generate bash -c "rm -f CH01_SEC07_2*.jpeg CH01_SEC07_2*.png"
//go:generate gd -o CH01_SEC07_2.md CH01_SEC07_2.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"log"
	"math"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	x := square(1000)
	show.JPEG(scaled(grayImage(x, 0, 1), 600), nil, "", "Unrotated matrix")

	/*{md}
	Neither Gonum nor the standard library rotates matrices, so scikit-image's
	`rotate` is replaced by a function in the helper code below.
	*/

	xRot := rotate(x, 10)
	show.JPEG(scaled(grayImage(xRot, 0, 1), 600), nil, "", "Rotated matrix")

	/*{md}
	All but the first singular value of the unrotated matrix are zero, as are the
	last of those of the rotated matrix. The very small values in the plots are
	rounding errors, so they differ from those in the Python plots, and
	many here are too small to be shown.
	*/

	show.PNG(spectrumPlot(singularValues(x)), "", "Unrotated matrix: spectrum")
	show.PNG(spectrumPlot(singularValues(xRot)), "", "Rotated matrix: spectrum")
}

/*{md}
The code below is helper code only.
*/

// square returns an n×n matrix of zeros with a square of ones in the middle.
func square(n int) *mat.Dense {
	x := mat.NewDense(n, n, nil)
	q := n / 4
	for i := q - 1; i < 3*q; i++ {
		for j := q - 1; j < 3*q; j++ {
			x.Set(i, j, 1)
		}
	}
	return x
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

// rotate returns a rotated counterclockwise about its center. Elements are found
// by linear interpolation, with zeros beyond the edges of a. All elements that
// are not zero are then set to one.
func rotate(a *mat.Dense, degrees float64) *mat.Dense {
	rows, cols := a.Dims()
	at := func(i, j int) float64 {
		if i < 0 || rows <= i || j < 0 || cols <= j {
			return 0
		}
		return a.At(i, j)
	}
	sin, cos := math.Sincos(degrees * math.Pi / 180)
	midRow, midCol := float64(rows-1)/2, float64(cols-1)/2
	dst := mat.NewDense(rows, cols, nil)
	dst.Apply(func(i, j int, _ float64) float64 {
		y, x := float64(i)-midRow, float64(j)-midCol
		row := math.Floor(x*sin + y*cos + midRow)
		col := math.Floor(x*cos - y*sin + midCol)
		dy := x*sin + y*cos + midRow - row
		dx := x*cos - y*sin + midCol - col
		r, c := int(row), int(col)
		v := (1-dy)*((1-dx)*at(r, c)+dx*at(r, c+1)) + dy*((1-dx)*at(r+1, c)+dx*at(r+1, c+1))
		if v != 0 {
			return 1
		}
		return 0
	}, dst)
	return dst
}

func spectrumPlot(s []float64) image.Image {
	p := plot.New()
	p.Y.Scale = plot.LogScale{}
	l, points := spectrum(s, color.Black)
	p.Add(plotter.NewGrid(), l, points)
	p.X.Min, p.X.Max = -50, 1050
	p.Y.Min, p.Y.Max = 1e-16, 1e4
	p.Y.Tick.Marker = powerTicks()
	img := vgimg.New(14*vg.Centimeter, 14*vg.Centimeter)
	p.Draw(draw.New(img))
	return img.Image()
}

// spectrum returns lines and circles showing the singular values in s. Values
// that are not above zero are left out since they cannot be shown on a log scale.
func spectrum(s []float64, col color.Color) (*plotter.Line, *plotter.Scatter) {
	var xy plotter.XYs
	for i, v := range s {
		if v > 0 {
			xy = append(xy, plotter.XY{X: float64(i), Y: v})
		}
	}
	l, p, err := plotter.NewLinePoints(xy)
	if err != nil {
		log.Fatal(err)
	}
	l.LineStyle.Color = col
	p.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 2, Shape: draw.CircleGlyph{}}
	return l, p
}

// powerTicks returns ticks at every fourth power of ten from 1e-16 to 1e4.
func powerTicks() plot.ConstantTicks {
	var t plot.ConstantTicks
	for e := -16; e <= 4; e += 4 {
		t = append(t, plot.Tick{Value: math.Pow10(e), Label: fmt.Sprintf("1e%d", e)})
	}
	return t
}

func singularValues(a mat.Matrix) []float64 {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	return svd.Values(nil)
}
