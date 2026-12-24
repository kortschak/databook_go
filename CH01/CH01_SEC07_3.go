//go:generate bash -c "rm -f CH01_SEC07_3*.png"
//go:generate gd -o CH01_SEC07_3.md CH01_SEC07_3.go

package main

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"log"
	"math"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
	vgdraw "gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	const n = 1000
	x := square(n)

	// Sweep through 12 different angles, from 0:4:44 degrees
	colors := []color.Color{
		rgb(0, 0, 2./3),
		rgb(0, 0, 1),
		rgb(0, 1./3, 1),
		rgb(0, 2./3, 1),
		rgb(0, 1, 1),
		rgb(1./3, 1, 2./3),
		rgb(2./3, 1, 1./3),
		rgb(1, 1, 0),
		rgb(1, 2./3, 0),
		rgb(1, 1./3, 0),
		rgb(1, 0, 0),
		rgb(2./3, 0, 0),
	}

	img := image.NewRGBA(image.Rect(0, 0, n, n))
	draw.Draw(img, img.Bounds(), image.White, image.Point{}, draw.Src)
	p := spectraPlot()
	paint(img, x, colors[0])
	l, points := spectrum(singularValues(x), colors[0])
	p.Add(l, points)
	show.PNG(sideBySide(img, p), "", "Unrotated")

	/*{md}
	All but the first singular value of the unrotated square are zero, as are the
	last of those of the rotated squares. The very small values in the plots are
	rounding errors, so they differ from those in the Python plots.

	The Python code sets the elements of each rotated square to the number of the
	angle, counting from zero, before finding the singular values. This multiplies
	the singular values by that number, so those for an angle of zero are all zero
	and are missing from its plot. The elements are left as one here.
	*/

	p = spectraPlot()
	for j, col := range colors {
		xRot := rotate(x, float64(j*4)) // rotate by theta = j*4 degrees
		paint(img, xRot, col)
		l, points := spectrum(singularValues(xRot), col)
		p.Add(l, points)
	}
	show.PNG(sideBySide(img, p), "", "Rotated by 0 to 44 degrees")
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

func rgb(r, g, b float64) color.Color {
	return color.RGBA{R: uint8(255 * r), G: uint8(255 * g), B: uint8(255 * b), A: 255}
}

func spectraPlot() *plot.Plot {
	p := plot.New()
	p.Y.Scale = plot.LogScale{}
	p.Add(plotter.NewGrid())
	p.Y.Tick.Marker = powerTicks()
	return p
}

// powerTicks returns ticks at every fourth power of ten from 1e-16 to 1e4.
func powerTicks() plot.ConstantTicks {
	var t plot.ConstantTicks
	for e := -16; e <= 4; e += 4 {
		t = append(t, plot.Tick{Value: math.Pow10(e), Label: fmt.Sprintf("1e%d", e)})
	}
	return t
}

// paint colors the pixels of img where the elements of a are not zero.
func paint(img *image.RGBA, a *mat.Dense, col color.Color) {
	rows, cols := a.Dims()
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			if a.At(i, j) != 0 {
				img.Set(j, i, col)
			}
		}
	}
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
	p.GlyphStyle = vgdraw.GlyphStyle{Color: col, Radius: 2, Shape: vgdraw.CircleGlyph{}}
	return l, p
}

func singularValues(a mat.Matrix) []float64 {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	return svd.Values(nil)
}

// sideBySide returns an image with img on the left and p on the right. It sets the
// limits of the axes of p, since adding data to a plot can widen them.
func sideBySide(img image.Image, p *plot.Plot) image.Image {
	p.X.Min, p.X.Max = -50, 1050
	p.Y.Min, p.Y.Max = 1e-16, 1e4
	left := plot.New()
	left.HideAxes()
	rect := img.Bounds()
	left.Add(plotter.NewImage(img, 0, 0, float64(rect.Dx()), float64(rect.Dy())))
	c := vgimg.New(24*vg.Centimeter, 12*vg.Centimeter)
	tiles := vgdraw.Tiles{Rows: 1, Cols: 2, PadX: 5 * vg.Millimeter}
	left.Draw(tiles.At(vgdraw.New(c), 0, 0))
	p.Draw(tiles.At(vgdraw.New(c), 1, 0))
	return c.Image()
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
