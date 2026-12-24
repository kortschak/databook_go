//go:generate bash -c "rm -f CH01_SEC08_RSVD*.jpeg CH01_SEC08_RSVD*.png"
//go:generate gd -o CH01_SEC08_RSVD.md CH01_SEC08_RSVD.go

package main

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"log"
	"math"
	"math/rand"
	"os"
	"path/filepath"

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
	x := readMean(filepath.FromSlash("../DATA/jupiter.jpg")) // Convert RGB -> grayscale
	rnd := rand.New(rand.NewSource(1))

	u, s, v := thinSVD(x) // Deterministic SVD

	const (
		r = 400 // Target rank
		q = 1   // Power iterations
		p = 5   // Oversampling parameter
	)
	rU, rS, rV := rSVD(x, r, q, p, rnd)

	// Reconstruction
	xSVD := approx(u, s, v, r)
	xrSVD := approx(rU, rS, rV, r)

	/*{md}
	The relative errors are found using the spectral norm, the greatest singular
	value. `np.linalg.norm(x, ord=2)` gives this norm, but `mat.Norm(x, 2)` is the
	Frobenius norm. The error of the deterministic approximation is the first
	singular value that was left out. The Python code keeps one more singular value
	than the target rank.
	*/
	fmt.Println("SVD error: ", s[r]/s[0])
	fmt.Println("rSVD error:", spectralDistance(x, xrSVD)/s[0])

	show.JPEG(scaled(grayImage(x, 0, 255), 600), nil, "", "Original image")
	show.JPEG(scaled(grayImage(xSVD, 0, 255), 600), nil, "", "SVD")
	show.JPEG(scaled(grayImage(xrSVD, 0, 255), 600), nil, "", "Randomized SVD")

	// Illustrate power iterations
	const n = 100
	u, _, v = thinSVD(gaussian(1000, n, rnd))
	s = make([]float64, n)
	for i := range s {
		s[i] = 1 - float64(i)/n
	}
	x = approx(u, s, v, n)

	plt := plot.New()
	plt.Legend.Top = true
	addLine := func(name string, s []float64, col color.Color) {
		l, points, err := plotter.NewLinePoints(sliceToXYs(s))
		if err != nil {
			log.Fatal(err)
		}
		l.LineStyle.Color = col
		points.GlyphStyle = draw.GlyphStyle{Color: col, Radius: 2, Shape: draw.CircleGlyph{}}
		plt.Add(l, points)
		plt.Legend.Add(name, l, points)
	}
	addLine("SVD", s, color.Black)
	y := mat.DenseCopyOf(x)
	for i, col := range []color.Color{
		color.RGBA{G: 170, B: 255, A: 255},
		color.RGBA{R: 85, G: 255, B: 170, A: 255},
		color.RGBA{R: 255, G: 255, A: 255},
		color.RGBA{R: 255, G: 85, A: 255},
		color.RGBA{R: 170, A: 255},
	} {
		powerIterate(y, x)
		_, sq, _ := thinSVD(y)
		addLine(fmt.Sprintf("rSVD, q = %d", i+1), sq, col)
	}
	img := vgimg.New(24*vg.Centimeter, 10*vg.Centimeter)
	plt.Draw(draw.New(img))
	show.PNG(img.Image(), "", "")
}

/*{md}
The code below is helper code only.
*/

// readMean returns the means of the red, green and blue values of the image at
// path.
func readMean(path string) *mat.Dense {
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
	a.Apply(func(i, j int, _ float64) float64 {
		c := color.RGBAModel.Convert(img.At(rect.Min.X+j, rect.Min.Y+i)).(color.RGBA)
		return (float64(c.R) + float64(c.G) + float64(c.B)) / 3
	}, a)
	return a
}

// rSVD returns the randomized SVD of x with rank r+p, using q power iterations.
func rSVD(x *mat.Dense, r, q, p int, rnd *rand.Rand) (u *mat.Dense, s []float64, v *mat.Dense) {
	// Step 1: Sample column space of X with P matrix
	rows, cols := x.Dims()
	var z mat.Dense
	z.Mul(x, gaussian(cols, r+p, rnd))
	for range q {
		powerIterate(&z, x)
	}
	var qr mat.QR
	qr.Factorize(&z)

	// Step 2: Compute SVD on projected Y = Q.T @ X
	//
	// Gonum's Q is square, so take the columns that span the samples.
	var qFull, y mat.Dense
	qr.QTo(&qFull)
	basis := qFull.Slice(0, rows, 0, r+p)
	y.Mul(basis.T(), x)
	uY, s, v := thinSVD(&y)
	u = new(mat.Dense)
	u.Mul(basis, uY)
	return u, s, v
}

func thinSVD(a mat.Matrix) (u *mat.Dense, s []float64, v *mat.Dense) {
	var svd mat.SVD
	ok := svd.Factorize(a, mat.SVDThin)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	u, v = new(mat.Dense), new(mat.Dense)
	svd.UTo(u)
	svd.VTo(v)
	return u, svd.Values(nil), v
}

// gaussian returns an r×c matrix of normally distributed random values.
func gaussian(r, c int, rnd *rand.Rand) *mat.Dense {
	dst := mat.NewDense(r, c, nil)
	dst.Apply(func(_, _ int, _ float64) float64 { return rnd.NormFloat64() }, dst)
	return dst
}

// powerIterate replaces z with x*x'*z.
func powerIterate(z, x *mat.Dense) {
	var tmp mat.Dense
	tmp.Mul(x.T(), z)
	z.Mul(x, &tmp)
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

// spectralDistance returns the greatest singular value of a-b.
func spectralDistance(a, b *mat.Dense) float64 {
	var diff mat.Dense
	diff.Sub(a, b)
	var svd mat.SVD
	ok := svd.Factorize(&diff, mat.SVDNone)
	if !ok {
		log.Fatal("failed to factorize matrix")
	}
	return svd.Values(nil)[0]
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

func sliceToXYs(s []float64) plotter.XYs {
	xy := make(plotter.XYs, len(s))
	for i, v := range s {
		xy[i] = plotter.XY{X: float64(i), Y: v}
	}
	return xy
}
