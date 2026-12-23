//go:generate bash -c "rm -f CH02_SEC06_2_Compress*.jpeg"
//go:generate gd -o CH02_SEC06_2_Compress.md CH02_SEC06_2_Compress.go

package main

import (
	"fmt"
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
)

func main() {
	b := readGray(filepath.FromSlash("../DATA/dog.jpg"))

	bt := fft2(b)
	coeffs := bt.RawCMatrix().Data
	sorted := make([]float64, len(coeffs))
	cmplxs.Abs(sorted, coeffs)
	sort.Float64s(sorted) // Sort by magnitude

	// Zero out all small coefficients and inverse transform
	rows, cols := b.Dims()
	for _, keep := range []float64{0.1, 0.05, 0.01, 0.002} {
		thresh := threshold(sorted, keep)
		low := mat.NewCDense(rows, cols, nil)
		for i, v := range coeffs {
			if cmplx.Abs(v) > thresh {
				low.RawCMatrix().Data[i] = v
			}
		}
		aLow := ifft2(low) // Compressed image
		show.JPEG(scaled(grayImage(aLow, 0, 255), 600), nil, "", fmt.Sprintf("Compressed image: keep = %v", keep))
	}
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
