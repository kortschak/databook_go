//go:generate bash -c "rm -f CH02_SEC06_3_Denoise*.jpeg"
//go:generate gd -o CH02_SEC06_3_Denoise.md CH02_SEC06_3_Denoise.go

package main

import (
	"image"
	"image/color"
	_ "image/jpeg"
	"log"
	"math"
	"math/cmplx"
	"math/rand"
	"os"
	"path/filepath"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/mat"
)

func main() {
	b := readGray(filepath.FromSlash("../DATA/dog.jpg"))

	/*{md}
	The Python code converts the noise to `uint8` before scaling it, which leaves
	only a few distinct values: most are zero and negative values wrap around.
	Here the noise is scaled first and then limited to the range of a `uint8`.

	The filter in the Python code is also centered one element away from the zero
	frequency in each direction. Here it is centered on the zero frequency.
	*/

	// Add some noise
	rnd := rand.New(rand.NewSource(1))
	var noisy mat.Dense
	noisy.Apply(func(_, _ int, v float64) float64 {
		noise := math.Trunc(200 * rnd.NormFloat64())
		return v + math.Min(math.Max(0, noise), 255)
	}, b)
	show.JPEG(scaled(grayImage(&noisy, mat.Min(&noisy), mat.Max(&noisy)), 600), nil, "", "Noisy image")

	bt := fft2(&noisy)
	f := logAbs(bt) // Put FFT on log scale
	show.JPEG(scaled(grayImage(f, mat.Min(f), mat.Max(f)), 600), nil, "", "Noisy FFT")

	// Remove all coefficients outside a radius of 150 from the zero frequency
	rows, cols := bt.Dims()
	rowFFT := fourier.NewCmplxFFT(rows)
	colFFT := fourier.NewCmplxFFT(cols)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			y := rowFFT.Freq(i) * float64(rows)
			x := colFFT.Freq(j) * float64(cols)
			if x*x+y*y >= 150*150 {
				bt.Set(i, j, 0)
			}
		}
	}
	fFilt := logAbs(bt)
	show.JPEG(scaled(grayImage(fFilt, mat.Min(fFilt), mat.Max(fFilt)), 600), nil, "", "Filtered FFT")

	bFilt := ifft2(bt)
	show.JPEG(scaled(grayImage(bFilt, mat.Min(bFilt), mat.Max(bFilt)), 600), nil, "", "Filtered image")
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
