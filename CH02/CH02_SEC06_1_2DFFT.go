//go:generate bash -c "rm -f CH02_SEC06_1_2DFFT*.jpeg"
//go:generate gd -o CH02_SEC06_1_2DFFT.md CH02_SEC06_1_2DFFT.go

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

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/dsp/fourier"
	"gonum.org/v1/gonum/mat"
)

func main() {
	b := readGray(filepath.FromSlash("../DATA/dog.jpg"))
	show.JPEG(scaled(grayImage(b, 0, 255), 600), nil, "", "Original image")

	rows, cols := b.Dims()
	c := mat.NewCDense(rows, cols, nil)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			c.Set(i, j, complex(b.At(i, j), 0))
		}
	}

	// Compute row-wise FFT
	fftRows(c)
	noShift := func(i int) int { return i }
	colShift := fourier.NewCmplxFFT(cols).ShiftIdx
	rowFFT := logAbs(c, noShift, colShift)
	show.JPEG(scaled(grayImage(rowFFT, mat.Min(rowFFT), mat.Max(rowFFT)), 600), nil, "", "Row-wise FFT")

	// Compute column-wise FFT
	fftCols(c)
	rowShift := fourier.NewCmplxFFT(rows).ShiftIdx
	fft2 := logAbs(c, rowShift, colShift)
	show.JPEG(scaled(grayImage(fft2, mat.Min(fft2), mat.Max(fft2)), 600), nil, "", "2D FFT")

	/*{md}
	The Python code notes that NumPy's `fft2` is a more efficient way to do this.
	Gonum does not have a function for this, but transforming the rows and then the
	columns is all that is needed. The `dsp/fourier` documentation has
	[examples](https://pkg.go.dev/gonum.org/v1/gonum/dsp/fourier#pkg-examples) that
	use the real and the complex FFT types.
	*/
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

// fftRows replaces each row of c with its Fourier coefficients.
func fftRows(c *mat.CDense) {
	raw := c.RawCMatrix()
	fft := fourier.NewCmplxFFT(raw.Cols)
	for i := 0; i < raw.Rows; i++ {
		row := raw.Data[i*raw.Stride : i*raw.Stride+raw.Cols]
		fft.Coefficients(row, row)
	}
}

// logAbs returns the logarithm of the magnitude of the elements of c after
// reordering its rows and columns. Magnitudes below one are treated as one to
// avoid infinities.
func logAbs(c *mat.CDense, rowIdx, colIdx func(int) int) *mat.Dense {
	rows, cols := c.Dims()
	dst := mat.NewDense(rows, cols, nil)
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			v := cmplx.Abs(c.At(rowIdx(i), colIdx(j)))
			dst.Set(i, j, math.Log(math.Max(1, v)))
		}
	}
	return dst
}

// fftCols replaces each column of c with its Fourier coefficients.
func fftCols(c *mat.CDense) {
	rows, cols := c.Dims()
	fft := fourier.NewCmplxFFT(rows)
	col := make([]complex128, rows)
	for j := 0; j < cols; j++ {
		for i := range col {
			col[i] = c.At(i, j)
		}
		fft.Coefficients(col, col)
		for i, v := range col {
			c.Set(i, j, v)
		}
	}
}
