//go:generate bash -c "rm -f CH03_SEC01_Compress*.jpeg CH03_SEC01_Compress*.png"
//go:generate gd -o CH03_SEC01_Compress.md CH03_SEC01_Compress.go

package main

import (
	"image"
	"image/color"
	_ "image/jpeg"
	"log"
	"math"
	"math/cmplx"
	"os"
	"path/filepath"
	"sort"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/cmplxs"
	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/mat"
	"gonum.org/v1/plot"
	"gonum.org/v1/plot/palette"
	"gonum.org/v1/plot/vg"
	"gonum.org/v1/plot/vg/draw"
	"gonum.org/v1/plot/vg/vgimg"
)

func main() {
	abw := readGray(filepath.FromSlash("../DATA/jelly.jpg"))
	show.JPEG(scaled(grayImage(abw, 0, 255), 600), nil, "", "Original image")

	// Compute FFT of image using fft2
	at := fft2(abw)
	f := logAbs(at) // Put FFT on log scale
	show.JPEG(scaled(grayImage(f, mat.Min(f), mat.Max(f)), 600), nil, "", "FFT")

	// Zero out all small coefficients and inverse transform
	coeffs := at.RawCMatrix().Data
	sorted := make([]float64, len(coeffs))
	cmplxs.Abs(sorted, coeffs)
	sort.Float64s(sorted)
	const keep = 0.05
	thresh := threshold(sorted, keep)
	for i, v := range coeffs {
		if cmplx.Abs(v) <= thresh {
			coeffs[i] = 0
		}
	}
	fLow := logAbs(at) // Put FFT on log scale
	show.JPEG(scaled(grayImage(fLow, mat.Min(fLow), mat.Max(fLow)), 600), nil, "", "Thresholded FFT")

	// Plot reconstruction
	aLow := ifft2(at)
	show.JPEG(scaled(grayImage(aLow, 0, 255), 600), nil, "", "Compressed image")

	/*{md}
	Gonum does not provide 3D plots, so the surfaces are drawn by a plotter in the
	helper code below. They are not mirrored left to right as they are in the
	Python plots.
	*/

	img := vgimg.New(20*vg.Centimeter, 14*vg.Centimeter)
	dc := draw.New(img)
	tiles := draw.Tiles{Rows: 1, Cols: 2, PadX: vg.Centimeter}
	for i, elevation := range []float64{90, 60} {
		p := plot.New()
		p.HideAxes()
		p.Add(surface{z: every(5, abw), elevation: elevation * math.Pi / 180})
		p.Draw(tiles.At(dc, i, 0))
	}
	show.PNG(img.Image(), "", "Image as a surface, from above and from an elevation of 60 degrees")
}

/*{md}
The code below is helper code only.
*/

// readGray returns the gray scale values of the image at path.
func readGray(path string) *mat.Dense {
	f, err := os.Open(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		log.Fatal(err)
	}
	rect := img.Bounds()
	a := mat.NewDense(rect.Dy(), rect.Dx(), nil)
	for i := 0; i < rect.Dy(); i++ {
		for j := 0; j < rect.Dx(); j++ {
			c := color.GrayModel.Convert(img.At(rect.Min.X+j, rect.Min.Y+i)).(color.Gray)
			a.Set(i, j, float64(c.Y))
		}
	}
	return a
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

// fft2 returns the two-dimensional Fourier coefficients of a.
func fft2(a mat.Matrix) *mat.CDense {
	r, c := a.Dims()
	dst := mat.NewCDense(r, c, nil)
	for i := 0; i < r; i++ {
		for j := 0; j < c; j++ {
			dst.Set(i, j, complex(a.At(i, j), 0))
		}
	}
	transformRows(dst, (*fourier.CmplxFFT).Coefficients)
	transformCols(dst, (*fourier.CmplxFFT).Coefficients)
	return dst
}

// logAbs returns the logarithm of one plus the magnitude of the elements of c
// with the zero frequency element moved to the center.
func logAbs(c *mat.CDense) *mat.Dense {
	rows, cols := c.Dims()
	rowFFT := fourier.NewCmplxFFT(rows)
	colFFT := fourier.NewCmplxFFT(cols)
	dst := mat.NewDense(rows, cols, nil)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			v := c.At(rowFFT.ShiftIdx(i), colFFT.ShiftIdx(j))
			dst.Set(i, j, math.Log(cmplx.Abs(v)+1))
		}
	}
	return dst
}

// threshold returns the magnitude exceeded by the fraction keep of the values in
// the sorted magnitudes.
func threshold(sorted []float64, keep float64) float64 {
	return sorted[int((1-keep)*float64(len(sorted)))]
}

// ifft2 returns the real part of the inverse of fft2, overwriting c.
func ifft2(c *mat.CDense) *mat.Dense {
	transformRows(c, (*fourier.CmplxFFT).Sequence)
	transformCols(c, (*fourier.CmplxFFT).Sequence)
	rows, cols := c.Dims()
	dst := mat.NewDense(rows, cols, nil)
	// Gonum's transforms are not normalized.
	n := float64(rows * cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			dst.Set(i, j, real(c.At(i, j))/n)
		}
	}
	return dst
}

type transform func(fft *fourier.CmplxFFT, dst, src []complex128) []complex128

func transformRows(c *mat.CDense, fn transform) {
	raw := c.RawCMatrix()
	fft := fourier.NewCmplxFFT(raw.Cols)
	for i := 0; i < raw.Rows; i++ {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		fn(fft, row, row)
	}
}

func transformCols(c *mat.CDense, fn transform) {
	rows, cols := c.Dims()
	fft := fourier.NewCmplxFFT(rows)
	col := make([]complex128, rows)
	for j := 0; j < cols; j++ {
		for i := range col {
			col[i] = c.At(i, j)
		}
		fn(fft, col, col)
		for i, v := range col {
			c.Set(i, j, v)
		}
	}
}

// surface is a plotter that draws the values in z as the heights of a surface
// seen from beyond its last row at an elevation in radians.
type surface struct {
	z         *mat.Dense
	elevation float64
}

var (
	_ plot.Plotter    = surface{}
	_ plot.DataRanger = surface{}
)

func (s surface) Plot(c draw.Canvas, p *plot.Plot) {
	colors := palette.Rainbow(256, palette.Blue, palette.Red, 1, 1, 1).Colors()
	min, max := mat.Min(s.z), mat.Max(s.z)
	trX, trY := p.Transforms(&c)
	corner := func(i, j int) vg.Point {
		x, y := s.project(i, j)
		return vg.Point{X: trX(x), Y: trY(y)}
	}

	// Work towards the viewer so that nearer parts hide farther parts.
	rows, cols := s.z.Dims()
	for i := 0; i < rows-1; i++ {
		for j := 0; j < cols-1; j++ {
			mean := (s.z.At(i, j) + s.z.At(i, j+1) + s.z.At(i+1, j) + s.z.At(i+1, j+1)) / 4
			col := colors[int((mean-min)/(max-min)*float64(len(colors)-1))]
			patch := []vg.Point{corner(i, j), corner(i, j+1), corner(i+1, j+1), corner(i+1, j)}
			c.FillPolygon(col, patch)
			// Cover the gaps left by anti-aliasing.
			c.StrokeLines(draw.LineStyle{Color: col, Width: vg.Points(0.25)}, append(patch, patch[0]))
		}
	}
}

func (s surface) DataRange() (xmin, xmax, ymin, ymax float64) {
	ymin, ymax = math.Inf(1), math.Inf(-1)
	rows, cols := s.z.Dims()
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			_, y := s.project(i, j)
			ymin = math.Min(ymin, y)
			ymax = math.Max(ymax, y)
		}
	}
	return 0, float64(cols - 1), ymin, ymax
}

// project returns the position in the plane of the plot of the surface at row i
// and column j.
func (s surface) project(i, j int) (x, y float64) {
	const heightScale = 0.75 // Greatest height relative to the number of rows.
	rows, _ := s.z.Dims()
	h := heightScale * float64(rows) * s.z.At(i, j) / 255
	sin, cos := math.Sincos(s.elevation)
	return float64(j), h*cos - float64(i)*sin
}

// every returns every nth row and column of a.
func every(n int, a mat.Matrix) *mat.Dense {
	r, c := a.Dims()
	dst := mat.NewDense((r+n-1)/n, (c+n-1)/n, nil)
	dst.Apply(func(i, j int, _ float64) float64 { return a.At(i*n, j*n) }, dst)
	return dst
}
