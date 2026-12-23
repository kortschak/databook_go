//go:generate bash -c "rm -f CH02_SEC06_5_WaveletCompress*.jpeg"
//go:generate gd -o CH02_SEC06_5_WaveletCompress.md CH02_SEC06_5_WaveletCompress.go

package main

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"

	drawimg "golang.org/x/image/draw"

	"github.com/kortschak/gd/show"

	"gonum.org/v1/gonum/mat"
)

func main() {
	b := readGray(filepath.FromSlash("../DATA/dog.jpg"))

	/*{md}
	Gonum does not provide wavelet transforms, so the Haar wavelet (`db1` in
	PyWavelets) is implemented in the helper code below.
	*/

	// Wavelet compression
	const levels = 4
	haar2(b, levels)

	coeffs := b.RawMatrix().Data
	sorted := make([]float64, len(coeffs))
	for i, v := range coeffs {
		sorted[i] = math.Abs(v)
	}
	sort.Float64s(sorted) // Sort by magnitude

	for _, keep := range []float64{0.1, 0.05, 0.01, 0.005} {
		// Threshold small coefficients
		thresh := threshold(sorted, keep)
		var recon mat.Dense
		recon.Apply(func(_, _ int, v float64) float64 {
			if math.Abs(v) > thresh {
				return v
			}
			return 0
		}, b)

		// Plot reconstruction
		ihaar2(&recon, levels)
		show.JPEG(scaled(grayImage(&recon, 0, 255), 600), nil, "", fmt.Sprintf("keep = %v", keep))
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

// haar2 replaces a with its Haar wavelet decomposition to the given number of
// levels. At each level the approximation is placed in the top left of the
// region being decomposed, with the detail coefficients in the remainder.
// This is the layout used by the PyWavelets coeffs_to_array function, except
// that no padding is added when a dimension is odd.
func haar2(a *mat.Dense, levels int) {
	r, c := a.Dims()
	for ; levels > 0; levels-- {
		eachRowCol(a, r, c, haar)
		r, c = (r+1)/2, (c+1)/2
	}
}

// threshold returns the magnitude exceeded by the fraction keep of the values in
// the sorted magnitudes.
func threshold(sorted []float64, keep float64) float64 {
	return sorted[int((1-keep)*float64(len(sorted)))]
}

// ihaar2 is the inverse of haar2.
func ihaar2(a *mat.Dense, levels int) {
	if levels == 0 {
		return
	}
	r, c := a.Dims()
	approx := a.Slice(0, (r+1)/2, 0, (c+1)/2).(*mat.Dense)
	ihaar2(approx, levels-1)
	eachRowCol(a, r, c, ihaar)
}

// eachRowCol applies fn to the rows and then the columns of the top left r×c
// region of a.
func eachRowCol(a *mat.Dense, r, c int, fn func(dst, src []float64)) {
	src := make([]float64, c)
	for i := 0; i < r; i++ {
		row := a.RawRowView(i)[:c]
		copy(src, row)
		fn(row, src)
	}
	src = make([]float64, r)
	dst := make([]float64, r)
	for j := 0; j < c; j++ {
		for i := range src {
			src[i] = a.At(i, j)
		}
		fn(dst, src)
		for i, v := range dst {
			a.Set(i, j, v)
		}
	}
}

// haar writes a single level Haar decomposition of src into dst, with the
// approximation coefficients first. If src has odd length its last element is
// repeated, and the resulting detail coefficient, which is zero, is omitted.
func haar(dst, src []float64) {
	n := len(src)
	approx, detail := dst[:(n+1)/2], dst[(n+1)/2:]
	for i := range detail {
		a, b := src[2*i], src[2*i+1]
		approx[i] = (a + b) / math.Sqrt2
		detail[i] = (a - b) / math.Sqrt2
	}
	if n%2 != 0 {
		approx[n/2] = src[n-1] * math.Sqrt2
	}
}

// ihaar is the inverse of haar.
func ihaar(dst, src []float64) {
	n := len(src)
	approx, detail := src[:(n+1)/2], src[(n+1)/2:]
	for i, d := range detail {
		dst[2*i] = (approx[i] + d) / math.Sqrt2
		dst[2*i+1] = (approx[i] - d) / math.Sqrt2
	}
	if n%2 != 0 {
		dst[n-1] = approx[n/2] / math.Sqrt2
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
